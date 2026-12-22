"""Telemetry contracts.

Telemetry must never fail a request. Every implementation here swallows its own errors,
logs them, and increments a dropped-records counter instead of propagating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from semcache.types import (
    CacheTier,
    ModelTier,
    RequestId,
    RequestStatus,
    RouteReason,
    TenantId,
    utcnow,
)


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """One durable row per request. This table is the dashboard's source of truth."""

    request_id: RequestId
    tenant_id: TenantId
    occurred_at: datetime = field(default_factory=utcnow)

    query_hash: str = ""
    """sha256 of the normalized query. We store the hash, not the text: the telemetry
    store must not become a second copy of customer data."""

    query_preview: str | None = None
    """First N chars, only when PII scanning passed and redaction is off."""

    cache_tier: CacheTier = CacheTier.MISS
    similarity: float | None = None
    verification_failed: bool = False

    model: str = ""
    model_tier: ModelTier = ModelTier.SMALL
    route_reason: RouteReason = RouteReason.FALLBACK
    escalated: bool = False
    complexity_score: float | None = None

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0

    latency_ms: float = 0.0
    cache_latency_ms: float = 0.0
    embed_latency_ms: float = 0.0
    provider_latency_ms: float = 0.0

    status: RequestStatus = RequestStatus.OK
    error_code: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def savings_usd(self) -> float:
        return max(0.0, self.baseline_cost_usd - self.cost_usd)


@runtime_checkable
class TelemetrySink(Protocol):
    """Durable destination for :class:`RequestRecord`.

    ``record`` must be non-blocking: enqueue and return. A full queue drops the oldest
    record and counts it, rather than applying backpressure to a user request.
    """

    name: str

    async def record(self, record: RequestRecord) -> None: ...

    async def flush(self) -> None:
        """Force-drain the queue. Called on shutdown and by tests."""
        ...

    async def start(self) -> None:
        """Spawn the background drain task."""
        ...

    async def aclose(self) -> None: ...


@runtime_checkable
class CostCalculator(Protocol):
    """Turns token usage into money, and computes the naive-policy counterfactual."""

    def cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float: ...

    def baseline_cost(self, input_tokens: int, output_tokens: int) -> float:
        """What this would have cost with no cache and the largest model."""
        ...


@runtime_checkable
class StatsRepository(Protocol):
    """Read side for the dashboard. All methods are time-bounded aggregate queries."""

    async def summary(
        self, tenant_id: TenantId | None, *, since: datetime, until: datetime
    ) -> dict[str, Any]:
        """Totals: requests, hit ratio, spend, savings, p50/p95/p99, escalation rate."""
        ...

    async def timeseries(
        self,
        tenant_id: TenantId | None,
        *,
        since: datetime,
        until: datetime,
        bucket: str = "hour",
    ) -> list[dict[str, Any]]: ...

    async def model_mix(
        self, tenant_id: TenantId | None, *, since: datetime, until: datetime
    ) -> list[dict[str, Any]]: ...

    async def recent(
        self, tenant_id: TenantId | None, *, limit: int = 50
    ) -> list[dict[str, Any]]: ...

    async def top_savers(
        self, tenant_id: TenantId | None, *, since: datetime, limit: int = 10
    ) -> list[dict[str, Any]]: ...
