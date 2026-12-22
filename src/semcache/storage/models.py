"""SQLAlchemy 2.0 declarative models for the telemetry store.

Three tables, each with a different job:

``tenants``
    Who is allowed in and what they may spend. Small, read-mostly, cached upstream.
``request_records``
    Append-only, one row per request. This is the dashboard's source of truth and the
    only place the savings headline can be recomputed from.
``daily_spend``
    A running per-tenant, per-day rollup. It exists purely so the budget guard can
    answer "how much has this tenant spent today?" with a single primary-key lookup
    instead of a ``SUM`` over ``request_records`` on every request.

Postgres-specific on purpose: ``JSONB``, partial indexes, ``FILTER``-ed aggregates and
``percentile_cont`` are what make the dashboard queries cheap. There is no SQLite
fallback, and pretending otherwise would only hide that.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from semcache.telemetry.base import RequestRecord
from semcache.types import CacheTier, ModelTier, RequestStatus, RouteReason

# Money is NUMERIC, never float. A single request can cost 0.00000375 USD; accumulating
# millions of those as IEEE-754 doubles drifts, and the number this drifts away from is
# the savings figure the whole project exists to report. 12 digits with 8 after the
# point covers 9999.99999999 USD per request, which no single call will ever reach.
MONEY = Numeric(12, 8)

# The daily rollup sums many requests, so it needs more headroom than a single row.
MONEY_TOTAL = Numeric(14, 8)

# Budgets are set by humans in cents, not in billionths.
BUDGET = Numeric(12, 4)

# Latency and similarity are measurements, not money: double precision is correct and
# half the storage of NUMERIC. Drift of 1e-15 ms is not a business problem.
MEASURE: Double[float] = Double()


class Base(DeclarativeBase):
    """Declarative base. ``Base.metadata`` is what alembic autogenerates against."""


def _enum_check(table: str, column: str, enum_cls: type[StrEnum]) -> CheckConstraint:
    """Build a CHECK constraint from a Python enum.

    Generating the SQL from the enum means the constraint cannot silently drift from
    the code. The cost is that adding a member is a migration: that is deliberate for
    ``cache_tier``/``model_tier``/``status``, whose value sets are part of the dashboard
    contract, and the reason ``route_reason`` is *not* constrained here (see below).
    """
    allowed = ", ".join(f"'{member.value}'" for member in enum_cls)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"ck_{table}_{column}")


class TenantRow(Base):
    """An API consumer, its budget and its hashed credential."""

    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)

    # Only ever a digest. A leaked telemetry dump must not be a leaked key set, and
    # nothing in this service ever needs to reproduce the original key.
    api_key_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)

    daily_budget_usd: Mapped[Decimal] = mapped_column(
        BUDGET, nullable=False, server_default=text("10.0")
    )
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    def __repr__(self) -> str:
        return f"TenantRow(id={self.id!r}, active={self.active!r})"


# Serves: authenticate an inbound request by its key digest. One row, by equality,
# on every single request — the hottest lookup in the system after the cache itself.
# UNIQUE already implies an index; it is named here so migrations and EXPLAIN agree.
Index("ix_tenants_api_key_hash", TenantRow.api_key_hash, unique=True)


class RequestRecordRow(Base):
    """One durable row per request: the dashboard's source of truth.

    Mirrors :class:`semcache.telemetry.base.RequestRecord` field for field. If that
    dataclass gains a field, this table needs a migration — the sink would otherwise
    silently drop it.
    """

    __tablename__ = "request_records"

    # The caller's request id is the natural key, and making it the primary key makes
    # the write path idempotent: a sink retry after a partial failure re-inserts the
    # same rows and ON CONFLICT DO NOTHING absorbs them. The cost is a randomly ordered
    # B-tree on a text key; at telemetry volumes that is cheaper than deduplicating
    # a double-counted spend figure after the fact.
    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)

    # No foreign key to ``tenants`` on purpose: telemetry must never fail a request,
    # and an FK would make the write depend on tenant provisioning having happened
    # first (it has not, in dev, in tests, or in the first second after a signup).
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # sha256 hex of the normalized query. The store deliberately does not hold the
    # query text; ``query_preview`` is populated only when PII scanning passed.
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False, server_default=text("''"))
    query_preview: Mapped[str | None] = mapped_column(Text, nullable=True)

    cache_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    similarity: Mapped[float | None] = mapped_column(MEASURE, nullable=True)
    verification_failed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    model: Mapped[str] = mapped_column(String(128), nullable=False, server_default=text("''"))
    model_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    route_reason: Mapped[str] = mapped_column(String(32), nullable=False)
    escalated: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    complexity_score: Mapped[float | None] = mapped_column(MEASURE, nullable=True)

    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    cost_usd: Mapped[Decimal] = mapped_column(MONEY, nullable=False, server_default=text("0"))
    baseline_cost_usd: Mapped[Decimal] = mapped_column(
        MONEY, nullable=False, server_default=text("0")
    )

    latency_ms: Mapped[float] = mapped_column(MEASURE, nullable=False, server_default=text("0"))
    cache_latency_ms: Mapped[float] = mapped_column(
        MEASURE, nullable=False, server_default=text("0")
    )
    embed_latency_ms: Mapped[float] = mapped_column(
        MEASURE, nullable=False, server_default=text("0")
    )
    provider_latency_ms: Mapped[float] = mapped_column(
        MEASURE, nullable=False, server_default=text("0")
    )

    status: Mapped[str] = mapped_column(String(16), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # ``metadata`` is reserved on DeclarativeBase (it is the MetaData object), so the
    # attribute is ``meta`` while the column keeps the name the record uses.
    meta: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )

    __table_args__ = (
        _enum_check("request_records", "cache_tier", CacheTier),
        _enum_check("request_records", "model_tier", ModelTier),
        _enum_check("request_records", "status", RequestStatus),
        # route_reason is intentionally unconstrained: the router gains reasons as the
        # policy evolves, and a CHECK there would turn a routing tweak into a schema
        # migration. It is validated in Python at the sink boundary instead.
        CheckConstraint("input_tokens >= 0", name="ck_request_records_input_tokens"),
        CheckConstraint("output_tokens >= 0", name="ck_request_records_output_tokens"),
        CheckConstraint("cost_usd >= 0", name="ck_request_records_cost_usd"),
        CheckConstraint("baseline_cost_usd >= 0", name="ck_request_records_baseline_cost"),
    )

    def __repr__(self) -> str:
        return (
            f"RequestRecordRow(request_id={self.request_id!r}, "
            f"tenant_id={self.tenant_id!r}, cache_tier={self.cache_tier!r})"
        )


# Serves: every tenant-scoped dashboard query. summary(), timeseries(), model_mix()
# and top_savers() all filter `tenant_id = ? AND occurred_at BETWEEN ? AND ?`, and
# recent() reads the newest N for one tenant. DESC matches the ORDER BY so recent()
# is an index scan with no sort.
Index(
    "ix_request_records_tenant_time",
    RequestRecordRow.tenant_id,
    RequestRecordRow.occurred_at.desc(),
)

# Serves: the same queries with tenant_id=None (the operator's all-tenants view),
# where the tenant-leading index above cannot be used.
Index("ix_request_records_time", RequestRecordRow.occurred_at.desc())

# Serves: model_mix()'s GROUP BY model, and ad-hoc "what did gemini-2.5-pro cost us
# last week" investigations.
Index("ix_request_records_model", RequestRecordRow.model)

# Serves: summary()'s per-tier FILTER counts and the cache-tier breakdown panel.
Index("ix_request_records_cache_tier", RequestRecordRow.cache_tier)

# Serves: the error panel and alerting. Partial, because errors are a tiny fraction of
# rows: a full index on `status` would be three times the size and would still have to
# scan the 'ok' majority to find them.
Index(
    "ix_request_records_errors",
    RequestRecordRow.occurred_at.desc(),
    postgresql_where=text("status = 'error'"),
)


class DailySpendRow(Base):
    """Running per-tenant, per-day cost. The budget guard's only read.

    Kept current by an atomic ``INSERT ... ON CONFLICT DO UPDATE`` so concurrent
    requests add to the same counter instead of racing read-modify-write.
    """

    __tablename__ = "daily_spend"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)

    # UTC calendar day. Budgets reset at 00:00 UTC regardless of tenant locale: one
    # global boundary is explainable, per-tenant timezones are not worth the bugs.
    day: Mapped[date] = mapped_column(Date, primary_key=True)

    cost_usd: Mapped[Decimal] = mapped_column(MONEY_TOTAL, nullable=False, server_default=text("0"))
    request_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        CheckConstraint("cost_usd >= 0", name="ck_daily_spend_cost_usd"),
        CheckConstraint("request_count >= 0", name="ck_daily_spend_request_count"),
    )

    def __repr__(self) -> str:
        return (
            f"DailySpendRow(tenant_id={self.tenant_id!r}, day={self.day!r}, "
            f"cost_usd={self.cost_usd!r})"
        )


def record_to_row(record: RequestRecord) -> dict[str, Any]:
    """Flatten a :class:`RequestRecord` into column values for a bulk INSERT.

    Costs are converted to ``Decimal`` via ``str`` rather than ``Decimal(float)``:
    ``Decimal(0.1)`` is 0.1000000000000000055511151231257827, and NUMERIC(12,8) would
    happily store that noise. Enum members are ``StrEnum``, so ``str()`` yields the
    exact wire value the CHECK constraints and the dashboard expect.
    """
    return {
        "request_id": str(record.request_id),
        "tenant_id": str(record.tenant_id),
        "occurred_at": record.occurred_at,
        "query_hash": record.query_hash,
        "query_preview": record.query_preview,
        "cache_tier": str(CacheTier(record.cache_tier)),
        "similarity": record.similarity,
        "verification_failed": record.verification_failed,
        "model": record.model,
        "model_tier": str(ModelTier(record.model_tier)),
        "route_reason": str(RouteReason(record.route_reason)),
        "escalated": record.escalated,
        "complexity_score": record.complexity_score,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "cost_usd": Decimal(str(record.cost_usd)),
        "baseline_cost_usd": Decimal(str(record.baseline_cost_usd)),
        "latency_ms": record.latency_ms,
        "cache_latency_ms": record.cache_latency_ms,
        "embed_latency_ms": record.embed_latency_ms,
        "provider_latency_ms": record.provider_latency_ms,
        "status": str(RequestStatus(record.status)),
        "error_code": record.error_code,
        "metadata": record.metadata,
    }
