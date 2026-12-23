"""Repositories: the only place that knows SQL.

Everything the dashboard shows is computed by Postgres, not by Python. Pulling a
window of rows into the process and summing them there would be correct at ten
thousand rows and fatal at ten million; ``percentile_cont``, ``FILTER`` and
``date_trunc`` keep the work next to the data and the response shape small.

The JSON shapes returned by :class:`PostgresStatsRepository` are a published contract
with the dashboard. Changing a key here breaks a chart there.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Final, cast

from sqlalchemy import (
    ColumnElement,
    CursorResult,
    Select,
    delete,
    func,
    literal_column,
    select,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError

from semcache.logging import get_logger
from semcache.storage.db import Database
from semcache.storage.models import DailySpendRow, RequestRecordRow, TenantRow, record_to_row
from semcache.telemetry.base import RequestRecord
from semcache.types import CacheTier, ModelTier, RequestStatus, TenantId, utcnow

_log = get_logger(__name__)

_R: Final = RequestRecordRow

# Literal (not bound) so Postgres never has to infer the type of the percentile
# fraction. percentile_cont has an interval-ordered overload too, and an untyped
# parameter is exactly how you get a surprise "function is not unique" at 3am.
_P50: Final[ColumnElement[Any]] = literal_column("0.5")
_P95: Final[ColumnElement[Any]] = literal_column("0.95")
_P99: Final[ColumnElement[Any]] = literal_column("0.99")

# date_trunc's first argument is text. Mapping the caller's string onto a fixed set of
# pre-built literals means no user input ever reaches the SQL string.
_BUCKETS: Final[dict[str, ColumnElement[Any]]] = {
    "minute": literal_column("'minute'"),
    "hour": literal_column("'hour'"),
    "day": literal_column("'day'"),
    "week": literal_column("'week'"),
    "month": literal_column("'month'"),
}
DEFAULT_BUCKET: Final = "hour"

# Hard ceiling on row-returning endpoints. A dashboard asking for limit=1_000_000
# should get a capped answer, not a 2GB response and an OOM.
MAX_ROW_LIMIT: Final = 500


# --------------------------------------------------------------------- coercion
def _as_float(value: Any) -> float:
    """NUMERIC comes back as ``Decimal``; the JSON contract says float."""
    return 0.0 if value is None else float(value)


def _as_int(value: Any) -> int:
    return 0 if value is None else int(value)


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _iso(value: Any) -> str:
    return value.isoformat() if isinstance(value, datetime) else ""


def _ratio(numerator: float, denominator: float) -> float:
    """Division that returns 0.0 instead of exploding on an empty time window."""
    return numerator / denominator if denominator else 0.0


def _clamp_limit(limit: int) -> int:
    return max(1, min(limit, MAX_ROW_LIMIT))


def _savings_expr() -> ColumnElement[Decimal]:
    """Per-row savings, clamped at zero.

    Clamping per row, not on the total, mirrors ``RequestRecord.savings_usd``. A
    request routed to a model *more* expensive than the baseline (an escalation past
    it) is worth zero saved, not negative saved — otherwise one such request silently
    cancels out several genuine cache hits.
    """
    return func.greatest(_R.baseline_cost_usd - _R.cost_usd, 0)


# Select is variadic over its column types, so the type parameter is bound to an
# unpacked tuple: the helper accepts a select of any width and hands the same type
# back, instead of flattening every dashboard query to Select[Any].
def _window[StmtT: Select[*tuple[Any, ...]]](
    stmt: StmtT,
    tenant_id: TenantId | None,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> StmtT:
    """Apply the tenant and time predicates that every dashboard query shares.

    Half-open ``[since, until)``: adjacent buckets must not double-count the row that
    lands exactly on the boundary.
    """
    if since is not None:
        stmt = stmt.where(_R.occurred_at >= since)
    if until is not None:
        stmt = stmt.where(_R.occurred_at < until)
    if tenant_id is not None:
        stmt = stmt.where(_R.tenant_id == str(tenant_id))
    return stmt


# ------------------------------------------------------------------- write side
class RequestRepository:
    """Write path for :class:`RequestRecord`. Used only by the telemetry sink."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def bulk_insert(self, records: Sequence[RequestRecord]) -> int:
        """Insert a batch in a single multi-row INSERT.

        One statement, not ``len(records)`` statements: a 50-record batch over a 1ms
        link is 1ms this way and 50ms the other way, and the sink runs this on every
        flush interval forever.

        ``ON CONFLICT DO NOTHING`` on the request-id primary key makes the write
        idempotent, so the sink may safely retry a batch it is not sure landed. Returns
        the number of rows actually inserted (duplicates are not counted).
        """
        if not records:
            return 0

        values = [record_to_row(record) for record in records]
        stmt = (
            pg_insert(RequestRecordRow)
            .values(values)
            .on_conflict_do_nothing(index_elements=[RequestRecordRow.request_id])
        )
        async with self._db.session() as session:
            result = await session.execute(stmt)
        return int(cast("CursorResult[Any]", result).rowcount or 0)

    async def count(
        self, tenant_id: TenantId | None = None, *, since: datetime | None = None
    ) -> int:
        """Row count, for tests and for the retention job's dry run."""
        stmt = _window(select(func.count()).select_from(_R), tenant_id, since=since)
        async with self._db.session() as session:
            result = await session.execute(stmt)
        return _as_int(result.scalar())

    async def delete_older_than(self, cutoff: datetime) -> int:
        """Retention. Telemetry grows without bound otherwise, and old rows have no
        dashboard value once they fall out of the longest window the UI offers."""
        stmt = delete(_R).where(_R.occurred_at < cutoff)
        async with self._db.session() as session:
            result = await session.execute(stmt)
        deleted = int(cast("CursorResult[Any]", result).rowcount or 0)
        _log.info("telemetry.retention_pruned", rows=deleted, cutoff=cutoff.isoformat())
        return deleted


class TenantRepository:
    """Tenant lookup and provisioning."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def get(self, tenant_id: TenantId | str) -> TenantRow | None:
        async with self._db.session() as session:
            return await session.get(TenantRow, str(tenant_id))

    async def get_by_api_key_hash(self, api_key_hash: str) -> TenantRow | None:
        """Authenticate by credential digest.

        Takes the hash, never the key: hashing happens in the auth layer so a raw key
        never reaches a query log, a slow-query trace or a stack frame down here.
        """
        stmt = select(TenantRow).where(TenantRow.api_key_hash == api_key_hash)
        async with self._db.session() as session:
            return (await session.scalars(stmt)).one_or_none()

    async def list_active(self) -> list[TenantRow]:
        stmt = select(TenantRow).where(TenantRow.active.is_(True)).order_by(TenantRow.id)
        async with self._db.session() as session:
            return list((await session.scalars(stmt)).all())

    async def upsert(
        self,
        tenant_id: TenantId | str,
        *,
        name: str,
        api_key_hash: str,
        daily_budget_usd: float,
        active: bool = True,
    ) -> TenantRow:
        """Create or update a tenant, atomically. Used by seeding and admin tooling."""
        now = utcnow()
        stmt = pg_insert(TenantRow).values(
            id=str(tenant_id),
            name=name,
            api_key_hash=api_key_hash,
            daily_budget_usd=Decimal(str(daily_budget_usd)),
            active=active,
            created_at=now,
            updated_at=now,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[TenantRow.id],
            set_={
                "name": stmt.excluded.name,
                "api_key_hash": stmt.excluded.api_key_hash,
                "daily_budget_usd": stmt.excluded.daily_budget_usd,
                "active": stmt.excluded.active,
                "updated_at": stmt.excluded.updated_at,
            },
        )
        async with self._db.session() as session:
            rows = await session.scalars(
                stmt.returning(TenantRow), execution_options={"populate_existing": True}
            )
            return rows.one()


class PostgresBudgetTracker:
    """:class:`semcache.routing.types.BudgetTracker` backed by ``daily_spend``.

    Reads are a single primary-key lookup and writes are one atomic upsert, because
    this runs on the request hot path. A ``SELECT SUM(cost_usd) FROM request_records``
    would be correct and would also get slower every day the service stays up.

    **Failure policy: open.** If Postgres is unreachable, spend reads return 0.0 and
    the guard lets traffic through. The alternative — failing closed — turns a
    telemetry outage into a total outage. The exposure is bounded by how long the
    outage lasts, and the records still land in ``request_records`` afterwards, so the
    real spend is never lost, only temporarily unenforced.
    """

    def __init__(self, db: Database, *, default_budget_usd: float = 10.0) -> None:
        self._db = db
        self._default_budget_usd = default_budget_usd

    @staticmethod
    def _today() -> date:
        return utcnow().date()

    async def spent_today_usd(self, tenant_id: TenantId) -> float:
        stmt = select(DailySpendRow.cost_usd).where(
            DailySpendRow.tenant_id == str(tenant_id),
            DailySpendRow.day == self._today(),
        )
        try:
            async with self._db.session() as session:
                result = await session.execute(stmt)
                return _as_float(result.scalar_one_or_none())
        except SQLAlchemyError as exc:
            _log.warning("budget.read_failed_fail_open", tenant_id=str(tenant_id), error=str(exc))
            return 0.0

    async def record_spend(self, tenant_id: TenantId, amount_usd: float) -> None:
        """Add to today's running total atomically.

        ``INSERT ... ON CONFLICT DO UPDATE SET cost = daily_spend.cost + EXCLUDED.cost``
        does the add inside Postgres under the row lock. A read-modify-write in Python
        loses spend under concurrency, which is the one direction a budget guard must
        never be wrong in.
        """
        if amount_usd < 0:
            # Never let a bad caller push the running total negative: the CHECK would
            # abort the transaction and take the whole batch of spend with it.
            _log.warning(
                "budget.negative_spend_ignored",
                tenant_id=str(tenant_id),
                amount_usd=amount_usd,
            )
            return

        now = utcnow()
        stmt = pg_insert(DailySpendRow).values(
            tenant_id=str(tenant_id),
            day=now.date(),
            cost_usd=Decimal(str(amount_usd)),
            request_count=1,
            updated_at=now,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[DailySpendRow.tenant_id, DailySpendRow.day],
            set_={
                "cost_usd": DailySpendRow.cost_usd + stmt.excluded.cost_usd,
                "request_count": DailySpendRow.request_count + 1,
                "updated_at": stmt.excluded.updated_at,
            },
        )
        try:
            async with self._db.session() as session:
                await session.execute(stmt)
        except SQLAlchemyError as exc:
            _log.warning("budget.write_failed", tenant_id=str(tenant_id), error=str(exc))

    async def budget_usd(self, tenant_id: TenantId) -> float:
        """The tenant's cap, or the configured default for an unprovisioned tenant."""
        stmt = select(TenantRow.daily_budget_usd).where(TenantRow.id == str(tenant_id))
        try:
            async with self._db.session() as session:
                result = await session.execute(stmt)
                value = result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            _log.warning("budget.limit_read_failed", tenant_id=str(tenant_id), error=str(exc))
            return self._default_budget_usd
        return self._default_budget_usd if value is None else _as_float(value)


# -------------------------------------------------------------------- read side
class PostgresStatsRepository:
    """:class:`semcache.telemetry.base.StatsRepository` over ``request_records``.

    Every method is a single time-bounded aggregate query and every method returns
    zeros or an empty list for an empty window — the dashboard renders on first load,
    before any traffic exists, and must not see a 500 or a division by zero.
    """

    def __init__(self, db: Database) -> None:
        self._db = db

    # ------------------------------------------------------------------ summary
    async def summary(
        self, tenant_id: TenantId | None, *, since: datetime, until: datetime
    ) -> dict[str, Any]:
        """Headline numbers for one window.

        Conventions, fixed with the dashboard: ``hit_ratio`` and ``escalation_rate``
        are fractions in [0, 1]; ``saved_pct`` is a percentage in [0, 100].
        """
        tier_counts = {
            tier.value: func.count().filter(_R.cache_tier == tier.value).label(f"tier_{tier.value}")
            for tier in CacheTier
        }
        # Routing aggregates count only requests that actually reached the router.
        # A cache hit carries the model that originally produced the answer, so
        # counting it here would report provider traffic that never happened — and
        # would deflate the escalation rate, which is measured against routed
        # requests and is what the router's own ceiling is enforced on.
        routed = _R.cache_tier == CacheTier.MISS.value
        model_tier_counts = {
            tier.value: func.count()
            .filter(routed, _R.model_tier == tier.value)
            .label(f"mtier_{tier.value}")
            for tier in ModelTier
        }

        stmt = select(
            func.count().label("total"),
            func.count().filter(_R.status == RequestStatus.OK.value).label("ok"),
            func.count().filter(_R.status == RequestStatus.ERROR.value).label("error"),
            *tier_counts.values(),
            func.count().filter(_R.verification_failed.is_(True)).label("verification_rejects"),
            func.coalesce(func.sum(_R.cost_usd), 0).label("cost"),
            func.coalesce(func.sum(_R.baseline_cost_usd), 0).label("baseline"),
            func.coalesce(func.sum(_savings_expr()), 0).label("saved"),
            func.coalesce(func.percentile_cont(_P50).within_group(_R.latency_ms), 0.0).label("p50"),
            func.coalesce(func.percentile_cont(_P95).within_group(_R.latency_ms), 0.0).label("p95"),
            func.coalesce(func.percentile_cont(_P99).within_group(_R.latency_ms), 0.0).label("p99"),
            func.coalesce(func.avg(_R.latency_ms), 0.0).label("avg_ms"),
            func.count().filter(_R.escalated.is_(True)).label("escalations"),
            func.count().filter(routed).label("routed"),
            *model_tier_counts.values(),
            func.coalesce(func.sum(_R.input_tokens), 0).label("input_tokens"),
            func.coalesce(func.sum(_R.output_tokens), 0).label("output_tokens"),
        ).select_from(_R)

        stmt = _window(stmt, tenant_id, since=since, until=until)

        async with self._db.session() as session:
            row = (await session.execute(stmt)).mappings().one()

        total = _as_int(row["total"])
        misses = _as_int(row["tier_miss"])
        cost = _as_float(row["cost"])
        baseline = _as_float(row["baseline"])
        saved = _as_float(row["saved"])

        return {
            "window": {"since": since.isoformat(), "until": until.isoformat()},
            "requests": {
                "total": total,
                "ok": _as_int(row["ok"]),
                "error": _as_int(row["error"]),
            },
            "cache": {
                # Served-from-cache share of all requests. Misses are the denominator
                # too: "we answered 40% of traffic without calling a model" is the
                # claim the number has to support.
                "hit_ratio": _ratio(total - misses, total),
                "by_tier": {tier.value: _as_int(row[f"tier_{tier.value}"]) for tier in CacheTier},
                "verification_rejects": _as_int(row["verification_rejects"]),
            },
            "cost": {
                "actual_usd": cost,
                "baseline_usd": baseline,
                "saved_usd": saved,
                "saved_pct": _ratio(saved, baseline) * 100.0,
            },
            "latency_ms": {
                "p50": _as_float(row["p50"]),
                "p95": _as_float(row["p95"]),
                "p99": _as_float(row["p99"]),
                "avg": _as_float(row["avg_ms"]),
            },
            "routing": {
                # Denominator is routed requests, not all requests.
                "escalation_rate": _ratio(_as_float(row["escalations"]), _as_float(row["routed"])),
                "by_tier": {tier.value: _as_int(row[f"mtier_{tier.value}"]) for tier in ModelTier},
            },
            "tokens": {
                "input": _as_int(row["input_tokens"]),
                "output": _as_int(row["output_tokens"]),
            },
        }

    # --------------------------------------------------------------- timeseries
    async def timeseries(
        self,
        tenant_id: TenantId | None,
        *,
        since: datetime,
        until: datetime,
        bucket: str = DEFAULT_BUCKET,
    ) -> list[dict[str, Any]]:
        """Per-bucket trend lines. Buckets with no traffic are simply absent.

        Gap-filling belongs in the chart, not the query: a ``generate_series`` LEFT
        JOIN here would triple the cost of the most frequently polled endpoint to
        produce rows the frontend can infer for itself.
        """
        unit = _BUCKETS.get(bucket)
        if unit is None:
            # Unknown bucket is a caller bug, not a reason to 500 the dashboard.
            _log.warning("stats.unknown_bucket", bucket=bucket, fallback=DEFAULT_BUCKET)
            unit = _BUCKETS[DEFAULT_BUCKET]

        bucket_expr = func.date_trunc(unit, _R.occurred_at)
        stmt = select(
            bucket_expr.label("bucket"),
            func.count().label("requests"),
            func.count().filter(_R.cache_tier != CacheTier.MISS.value).label("hits"),
            func.coalesce(func.sum(_R.cost_usd), 0).label("cost"),
            func.coalesce(func.sum(_R.baseline_cost_usd), 0).label("baseline"),
            func.coalesce(func.sum(_savings_expr()), 0).label("saved"),
            func.coalesce(func.percentile_cont(_P95).within_group(_R.latency_ms), 0.0).label("p95"),
            func.coalesce(func.avg(_R.latency_ms), 0.0).label("avg_ms"),
        ).select_from(_R)

        windowed = (
            _window(stmt, tenant_id, since=since, until=until)
            .group_by(bucket_expr)
            .order_by(bucket_expr)
        )

        async with self._db.session() as session:
            rows = (await session.execute(windowed)).mappings().all()

        return [
            {
                "bucket": _iso(row["bucket"]),
                "requests": _as_int(row["requests"]),
                "hit_ratio": _ratio(_as_float(row["hits"]), _as_float(row["requests"])),
                "cost_usd": _as_float(row["cost"]),
                "baseline_usd": _as_float(row["baseline"]),
                "saved_usd": _as_float(row["saved"]),
                "p95_ms": _as_float(row["p95"]),
                "avg_ms": _as_float(row["avg_ms"]),
            }
            for row in rows
        ]

    # ---------------------------------------------------------------- model mix
    async def model_mix(
        self, tenant_id: TenantId | None, *, since: datetime, until: datetime
    ) -> list[dict[str, Any]]:
        """Spend and volume per model, busiest first.

        ``share`` is each model's fraction of requests in the window. It is computed
        in Python from the group counts rather than with a window function: the groups
        already partition the window, so the sum is exact and costs one less pass.
        """
        stmt = select(
            _R.model.label("model"),
            _R.model_tier.label("tier"),
            func.count().label("requests"),
            func.coalesce(func.sum(_R.cost_usd), 0).label("cost"),
            func.coalesce(func.avg(_R.latency_ms), 0.0).label("avg_ms"),
        ).select_from(_R)

        windowed = (
            _window(stmt, tenant_id, since=since, until=until)
            # Cache hits carry the model that first answered them. Counting those
            # here would claim provider calls that never happened; the panel is
            # explicitly about the calls that reached a provider.
            .where(_R.cache_tier == CacheTier.MISS.value)
            .group_by(_R.model, _R.model_tier)
            .order_by(func.count().desc())
        )

        async with self._db.session() as session:
            rows = (await session.execute(windowed)).mappings().all()

        total = float(sum(_as_int(row["requests"]) for row in rows))
        return [
            {
                "model": row["model"] or "",
                "tier": row["tier"] or "",
                "requests": _as_int(row["requests"]),
                "cost_usd": _as_float(row["cost"]),
                "avg_latency_ms": _as_float(row["avg_ms"]),
                "share": _ratio(_as_float(row["requests"]), total),
            }
            for row in rows
        ]

    # ------------------------------------------------------------------- recent
    async def recent(self, tenant_id: TenantId | None, *, limit: int = 50) -> list[dict[str, Any]]:
        """The newest N requests, for the live request table.

        Served straight off ``ix_request_records_tenant_time`` (or the all-tenant
        index): the DESC index order matches the ORDER BY, so there is no sort.
        """
        stmt = (
            select(
                _R.request_id,
                _R.occurred_at,
                _R.cache_tier,
                _R.model,
                _R.model_tier,
                _R.route_reason,
                _R.escalated,
                _R.similarity,
                _R.cost_usd,
                _savings_expr().label("saved"),
                _R.latency_ms,
                _R.status,
            )
            .select_from(_R)
            .order_by(_R.occurred_at.desc())
            .limit(_clamp_limit(limit))
        )
        stmt = _window(stmt, tenant_id)

        async with self._db.session() as session:
            rows = (await session.execute(stmt)).mappings().all()

        return [
            {
                "request_id": row["request_id"],
                "occurred_at": _iso(row["occurred_at"]),
                "cache_tier": row["cache_tier"],
                "model": row["model"] or "",
                "tier": row["model_tier"],
                "route_reason": row["route_reason"],
                "escalated": bool(row["escalated"]),
                "similarity": _opt_float(row["similarity"]),
                "cost_usd": _as_float(row["cost_usd"]),
                "saved_usd": _as_float(row["saved"]),
                "latency_ms": _as_float(row["latency_ms"]),
                "status": row["status"],
            }
            for row in rows
        ]

    # --------------------------------------------------------------- top savers
    async def top_savers(
        self, tenant_id: TenantId | None, *, since: datetime, limit: int = 10
    ) -> list[dict[str, Any]]:
        """The queries the cache earned the most money on.

        Restricted to cache hits: a miss paid full price and saved nothing, so
        including misses would rank "expensive queries" instead of "profitable cache
        entries", which is a different and much less actionable chart.
        """
        stmt = (
            select(
                _R.query_hash.label("query_hash"),
                func.max(_R.query_preview).label("query_preview"),
                func.count().label("hits"),
                func.coalesce(func.sum(_savings_expr()), 0).label("saved"),
            )
            .select_from(_R)
            .where(_R.cache_tier != CacheTier.MISS.value)
            .where(_R.query_hash != "")
            .group_by(_R.query_hash)
            .order_by(func.coalesce(func.sum(_savings_expr()), 0).desc())
            .limit(_clamp_limit(limit))
        )
        stmt = _window(stmt, tenant_id, since=since)

        async with self._db.session() as session:
            rows = (await session.execute(stmt)).mappings().all()

        return [
            {
                "query_hash": row["query_hash"],
                "query_preview": row["query_preview"],
                "hits": _as_int(row["hits"]),
                "saved_usd": _as_float(row["saved"]),
            }
            for row in rows
        ]
