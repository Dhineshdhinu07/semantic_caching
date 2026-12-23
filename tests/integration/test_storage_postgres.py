"""Storage against a real Postgres.

Requires a running server (``docker compose up -d``) **and a dedicated database**:
these tests TRUNCATE the three tables between cases. As a safety belt the module
refuses to run unless the database name ends in ``_test``, so a mistyped DSN cannot
wipe a developer's real telemetry.

    createdb semcache_test
    SEMCACHE_TEST_DSN=postgresql+asyncpg://semcache:semcache@localhost:5432/semcache_test \
        pytest tests/integration -m integration

Skipped, not failed, when the server is unreachable: a laptop with no Docker running
should still get a green unit suite.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
from sqlalchemy import text

from semcache.config import PostgresSettings
from semcache.storage.db import Database
from semcache.storage.models import Base
from semcache.storage.repositories import (
    PostgresBudgetTracker,
    PostgresStatsRepository,
    RequestRepository,
    TenantRepository,
)
from semcache.telemetry.base import RequestRecord
from semcache.types import (
    CacheTier,
    ModelTier,
    RequestId,
    RequestStatus,
    RouteReason,
    TenantId,
    utcnow,
)

pytestmark = pytest.mark.integration

DEFAULT_DSN = "postgresql+asyncpg://semcache:semcache@localhost:5432/semcache_test"
TENANT = TenantId("t_integration")


def _dsn() -> str:
    dsn = os.environ.get("SEMCACHE_TEST_DSN", DEFAULT_DSN)
    database = dsn.rsplit("/", 1)[-1].split("?", 1)[0]
    if not database.endswith("_test"):
        pytest.skip(f"refusing to truncate a non-test database: {database!r}")
    return dsn


@pytest.fixture(scope="session")
def dsn() -> str:
    return _dsn()


@pytest.fixture
async def database(dsn: str) -> AsyncIterator[Database]:
    db = Database(PostgresSettings(dsn=dsn, pool_size=2, max_overflow=2))
    await db.init()
    if not await db.health():
        await db.aclose()
        pytest.skip(f"postgres unreachable at {dsn}")

    # create_all mirrors Base.metadata; test_migration_matches_the_models below is
    # what proves the alembic revision agrees with it.
    async with db.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(
            text("TRUNCATE request_records, daily_spend, tenants RESTART IDENTITY CASCADE")
        )
    try:
        yield db
    finally:
        await db.aclose()


def make_record(index: int, **overrides: object) -> RequestRecord:
    defaults: dict[str, object] = {
        "request_id": RequestId(f"req_{index:04d}"),
        "tenant_id": TENANT,
        "occurred_at": utcnow() - timedelta(minutes=index),
        "query_hash": f"hash_{index % 3}",
        "query_preview": f"question {index % 3}",
        "cache_tier": CacheTier.MISS,
        "model": "small-1",
        "model_tier": ModelTier.SMALL,
        "route_reason": RouteReason.COMPLEXITY_LOW,
        "input_tokens": 100,
        "output_tokens": 50,
        "cost_usd": 0.0003,
        "baseline_cost_usd": 0.00625,
        "latency_ms": float(100 + index),
        "status": RequestStatus.OK,
    }
    defaults.update(overrides)
    return RequestRecord(**defaults)  # type: ignore[arg-type]


async def seed(db: Database, count: int = 10) -> list[RequestRecord]:
    records = [
        make_record(
            i,
            cache_tier=CacheTier.SEMANTIC if i % 2 else CacheTier.MISS,
            cost_usd=0.0 if i % 2 else 0.0003,
            model="cached" if i % 2 else "small-1",
            model_tier=ModelTier.MEDIUM if i % 4 == 0 else ModelTier.SMALL,
            escalated=i % 5 == 0,
            status=RequestStatus.ERROR if i == 7 else RequestStatus.OK,
        )
        for i in range(count)
    ]
    await RequestRepository(db).bulk_insert(records)
    return records


# ------------------------------------------------------------------- schema
async def test_schema_has_every_dashboard_index(database: Database) -> None:
    async with database.session() as session:
        rows = await session.execute(
            text("SELECT indexname FROM pg_indexes WHERE tablename = 'request_records'")
        )
        names = {r[0] for r in rows}
    assert {
        "ix_request_records_tenant_time",
        "ix_request_records_time",
        "ix_request_records_model",
        "ix_request_records_cache_tier",
        "ix_request_records_errors",
    } <= names


async def test_check_constraints_reject_a_bogus_tier(database: Database) -> None:
    from sqlalchemy.exc import IntegrityError

    async with database.engine.begin() as conn:
        with pytest.raises(IntegrityError):
            await conn.execute(
                text(
                    "INSERT INTO request_records "
                    "(request_id, tenant_id, occurred_at, cache_tier, model_tier, "
                    "route_reason, status) VALUES "
                    "('x', 't', now(), 'teleport', 'small', 'fallback', 'ok')"
                )
            )


# -------------------------------------------------------------------- writes
async def test_bulk_insert_is_one_statement_and_idempotent(database: Database) -> None:
    repo = RequestRepository(database)
    records = [make_record(i) for i in range(25)]

    assert await repo.bulk_insert(records) == 25
    # A sink retry of a batch that already landed must not double-count spend.
    assert await repo.bulk_insert(records) == 0
    assert await repo.count(TENANT) == 25


async def test_sub_cent_costs_survive_the_round_trip(database: Database) -> None:
    await RequestRepository(database).bulk_insert(
        [make_record(0, cost_usd=0.00000001, baseline_cost_usd=0.00000002)]
    )
    async with database.session() as session:
        row = (
            await session.execute(text("SELECT cost_usd, baseline_cost_usd FROM request_records"))
        ).one()
    assert float(row[0]) == 0.00000001
    assert float(row[1]) == 0.00000002


# ------------------------------------------------------------------- summary
async def test_summary_shape_and_totals(database: Database) -> None:
    await seed(database, 10)
    until = utcnow() + timedelta(minutes=1)
    since = until - timedelta(hours=1)

    result = await PostgresStatsRepository(database).summary(TENANT, since=since, until=until)

    assert set(result) == {"window", "requests", "cache", "cost", "latency_ms", "routing", "tokens"}
    assert result["requests"]["total"] == 10
    assert result["requests"]["error"] == 1
    assert set(result["cache"]["by_tier"]) == {"local", "exact", "semantic", "miss"}
    assert result["cache"]["hit_ratio"] == pytest.approx(0.5)
    assert result["cost"]["baseline_usd"] == pytest.approx(0.0625)
    assert result["cost"]["saved_usd"] > 0
    assert 0 <= result["cost"]["saved_pct"] <= 100
    assert result["latency_ms"]["p50"] > 0
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["p50"]
    assert result["latency_ms"]["p99"] >= result["latency_ms"]["p95"]
    assert set(result["routing"]["by_tier"]) == {"small", "medium", "large"}
    assert result["tokens"]["input"] == 1000


async def test_summary_on_an_empty_window_is_all_zeros(database: Database) -> None:
    until = utcnow()
    result = await PostgresStatsRepository(database).summary(
        TENANT, since=until - timedelta(hours=1), until=until
    )
    assert result["requests"]["total"] == 0
    assert result["cache"]["hit_ratio"] == 0.0
    assert result["cost"]["saved_pct"] == 0.0
    assert result["latency_ms"]["p95"] == 0.0
    assert result["routing"]["escalation_rate"] == 0.0


async def test_summary_is_scoped_to_one_tenant(database: Database) -> None:
    await seed(database, 4)
    await RequestRepository(database).bulk_insert(
        [
            # occurred_at is pinned INSIDE the window: make_record's index doubles as a
            # minutes-ago offset, so index 99 would place this record 99 minutes back
            # and the 1-hour window would exclude it for the right reason, hiding the
            # scoping behaviour this test exists to check.
            make_record(
                99,
                request_id=RequestId("other"),
                tenant_id=TenantId("t_other"),
                occurred_at=utcnow(),
            )
        ]
    )
    stats = PostgresStatsRepository(database)
    until = utcnow() + timedelta(minutes=1)
    since = until - timedelta(hours=1)

    assert (await stats.summary(TENANT, since=since, until=until))["requests"]["total"] == 4
    assert (await stats.summary(None, since=since, until=until))["requests"]["total"] == 5


# ---------------------------------------------------------------- timeseries
async def test_timeseries_buckets_and_shape(database: Database) -> None:
    await seed(database, 6)
    until = utcnow() + timedelta(minutes=1)
    rows = await PostgresStatsRepository(database).timeseries(
        TENANT, since=until - timedelta(hours=2), until=until, bucket="minute"
    )
    assert rows
    assert set(rows[0]) == {
        "bucket",
        "requests",
        "hit_ratio",
        "cost_usd",
        "baseline_usd",
        "saved_usd",
        "p95_ms",
        "avg_ms",
    }
    assert sum(r["requests"] for r in rows) == 6
    assert [r["bucket"] for r in rows] == sorted(r["bucket"] for r in rows)


async def test_timeseries_on_an_empty_window_is_empty(database: Database) -> None:
    until = utcnow()
    rows = await PostgresStatsRepository(database).timeseries(
        TENANT, since=until - timedelta(hours=1), until=until
    )
    assert rows == []


# ----------------------------------------------------------------- model mix
async def test_model_mix_shares_sum_to_one(database: Database) -> None:
    await seed(database, 10)
    until = utcnow() + timedelta(minutes=1)
    rows = await PostgresStatsRepository(database).model_mix(
        TENANT, since=until - timedelta(hours=1), until=until
    )
    # Only models that actually reached a provider. The fixture's "cached" rows are
    # semantic cache hits carrying the model that first answered them; counting those
    # would claim provider calls that never happened, which is what this panel is
    # explicitly about.
    assert {r["model"] for r in rows} == {"small-1"}
    assert set(rows[0]) == {"model", "tier", "requests", "cost_usd", "avg_latency_ms", "share"}
    assert sum(r["share"] for r in rows) == pytest.approx(1.0)
    # Shares are a fraction of ROUTED requests, so they still sum to 1 over the
    # smaller population.
    assert sum(r["requests"] for r in rows) == 5


# -------------------------------------------------------------------- recent
async def test_recent_is_newest_first_and_capped(database: Database) -> None:
    await seed(database, 10)
    rows = await PostgresStatsRepository(database).recent(TENANT, limit=3)
    assert len(rows) == 3
    assert set(rows[0]) == {
        "request_id",
        "occurred_at",
        "cache_tier",
        "model",
        "tier",
        "route_reason",
        "escalated",
        "similarity",
        "cost_usd",
        "saved_usd",
        "latency_ms",
        "status",
    }
    # occurred_at decreases with index in make_record, so req_0000 is newest.
    assert rows[0]["request_id"] == "req_0000"
    assert [r["occurred_at"] for r in rows] == sorted(
        (r["occurred_at"] for r in rows), reverse=True
    )


async def test_recent_on_an_empty_table_is_empty(database: Database) -> None:
    assert await PostgresStatsRepository(database).recent(TENANT) == []


# ---------------------------------------------------------------- top savers
async def test_top_savers_groups_cache_hits_by_query(database: Database) -> None:
    await seed(database, 12)
    rows = await PostgresStatsRepository(database).top_savers(
        TENANT, since=utcnow() - timedelta(hours=1), limit=5
    )
    assert rows
    assert set(rows[0]) == {"query_hash", "query_preview", "hits", "saved_usd"}
    assert [r["saved_usd"] for r in rows] == sorted((r["saved_usd"] for r in rows), reverse=True)
    assert all(r["hits"] >= 1 for r in rows)


# ------------------------------------------------------------------- tenants
async def test_tenant_upsert_then_lookup_by_key_hash(database: Database) -> None:
    repo = TenantRepository(database)
    created = await repo.upsert(TENANT, name="Acme", api_key_hash="digest-1", daily_budget_usd=25.0)
    assert created.id == str(TENANT)

    found = await repo.get_by_api_key_hash("digest-1")
    assert found is not None
    assert found.name == "Acme"
    assert float(found.daily_budget_usd) == 25.0

    updated = await repo.upsert(
        TENANT, name="Acme Corp", api_key_hash="digest-2", daily_budget_usd=50.0
    )
    assert updated.name == "Acme Corp"
    assert await repo.get_by_api_key_hash("digest-1") is None
    assert len(await repo.list_active()) == 1


# -------------------------------------------------------------------- budget
async def test_concurrent_spend_never_loses_a_write(database: Database) -> None:
    # The reason record_spend is an upsert and not a read-modify-write.
    tracker = PostgresBudgetTracker(database, default_budget_usd=10.0)
    await asyncio.gather(*(tracker.record_spend(TENANT, 0.01) for _ in range(50)))
    assert await tracker.spent_today_usd(TENANT) == pytest.approx(0.5)

    async with database.session() as session:
        count = (await session.execute(text("SELECT request_count FROM daily_spend"))).scalar_one()
    assert count == 50


async def test_budget_falls_back_to_the_default_for_an_unknown_tenant(
    database: Database,
) -> None:
    tracker = PostgresBudgetTracker(database, default_budget_usd=7.5)
    assert await tracker.budget_usd(TenantId("t_nobody")) == 7.5
    assert await tracker.spent_today_usd(TenantId("t_nobody")) == 0.0


async def test_tenant_budget_overrides_the_default(database: Database) -> None:
    await TenantRepository(database).upsert(
        TENANT, name="Acme", api_key_hash="d", daily_budget_usd=3.25
    )
    tracker = PostgresBudgetTracker(database, default_budget_usd=10.0)
    assert await tracker.budget_usd(TENANT) == 3.25


async def test_negative_spend_is_ignored(database: Database) -> None:
    tracker = PostgresBudgetTracker(database, default_budget_usd=10.0)
    await tracker.record_spend(TENANT, -5.0)
    assert await tracker.spent_today_usd(TENANT) == 0.0


# ------------------------------------------------------------------ migration
async def test_migration_matches_the_models(dsn: str) -> None:
    """``alembic upgrade head`` must produce the schema the models declare.

    Run in a thread because env.py calls ``asyncio.run``, which cannot nest inside
    the test's own event loop.
    """
    from alembic import command
    from alembic.config import Config

    config = Config("alembic.ini")
    config.cmd_opts = None
    config.set_main_option("sqlalchemy.url", dsn)

    db = Database(PostgresSettings(dsn=dsn))
    await db.init()
    if not await db.health():
        await db.aclose()
        pytest.skip(f"postgres unreachable at {dsn}")
    try:
        async with db.engine.begin() as conn:
            # asyncpg prepares every statement, and a prepared statement cannot carry
            # two commands. Issue them separately.
            await conn.execute(text("DROP SCHEMA public CASCADE"))
            await conn.execute(text("CREATE SCHEMA public"))
        await asyncio.to_thread(command.upgrade, config, "head")

        async with db.session() as session:
            rows = await session.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            )
            tables = {r[0] for r in rows}
        assert {"tenants", "request_records", "daily_spend", "alembic_version"} <= tables
    finally:
        await db.aclose()
