"""HTTP request/response models.

These are the public wire contract. They are deliberately separate from the internal
dataclasses in ``semcache.types``: the wire format must be free to stay stable while
internals change, and vice versa.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------- query


class QueryBody(BaseModel):
    """POST /api/v1/query"""

    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, Field(min_length=1, max_length=8000)]
    context: Annotated[str | None, Field(default=None, max_length=200_000)]
    """Retrieved RAG context. Supply it if you did your own retrieval."""

    system: Annotated[str | None, Field(default=None, max_length=8000)]
    model: Annotated[str | None, Field(default=None, max_length=120)]
    """Pin a specific model, bypassing the router. Recorded as route_reason=client_pinned."""

    max_output_tokens: Annotated[int, Field(default=1024, ge=1, le=32_000)]
    temperature: Annotated[float, Field(default=0.2, ge=0.0, le=2.0)]
    no_cache: Annotated[bool, Field(default=False)]
    """Skip cache lookup. The answer is still stored unless no_store is set."""

    no_store: Annotated[bool, Field(default=False)]
    """Do not persist this answer to the cache."""

    metadata: dict[str, Any] = Field(default_factory=dict)


class UsageBody(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class CostBody(BaseModel):
    actual_usd: float
    baseline_usd: float
    """What this request would have cost with no cache and the baseline model."""

    saved_usd: float


class CacheBody(BaseModel):
    tier: Literal["local", "exact", "semantic", "miss"]
    hit: bool
    similarity: float | None = None
    cached_at: datetime | None = None
    age_s: float | None = None


class RoutingBody(BaseModel):
    model: str
    tier: Literal["small", "medium", "large"]
    reason: str
    escalated: bool = False
    complexity_score: float | None = None


class TimingBody(BaseModel):
    total_ms: float
    cache_ms: float = 0.0
    embed_ms: float = 0.0
    provider_ms: float = 0.0


class QueryResponseBody(BaseModel):
    """The answer plus everything needed to explain and bill it."""

    request_id: str
    answer: str
    cache: CacheBody
    routing: RoutingBody
    usage: UsageBody
    cost: CostBody
    timing: TimingBody
    coalesced: bool = False
    """True if this request joined another identical in-flight call instead of
    making its own upstream call."""

    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------- admin


class InvalidateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str | None = None
    corpus_version: str | None = None
    all_for_tenant: bool = False


class InvalidateResponseBody(BaseModel):
    removed: int


# --------------------------------------------------------------------- errors


class ErrorBody(BaseModel):
    """Every non-2xx response has this shape."""

    code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


# --------------------------------------------------------------------- health


class HealthChecks(BaseModel):
    redis: bool
    postgres: bool
    provider: bool
    embedder: bool


class HealthBody(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    checks: HealthChecks
    detail: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------- stats
# Shapes below are mirrored by the dashboard's TypeScript types. Changing one
# without the other breaks the UI silently, so they are declared explicitly rather
# than returned as loose dicts.


class StatsWindow(BaseModel):
    since: datetime
    until: datetime


class StatsRequests(BaseModel):
    total: int
    ok: int
    error: int


class StatsCacheTiers(BaseModel):
    local: int
    exact: int
    semantic: int
    miss: int


class StatsCache(BaseModel):
    hit_ratio: float
    by_tier: StatsCacheTiers
    verification_rejects: int


class StatsCost(BaseModel):
    actual_usd: float
    baseline_usd: float
    saved_usd: float
    saved_pct: float


class StatsLatency(BaseModel):
    p50: float
    p95: float
    p99: float
    avg: float


class StatsModelTiers(BaseModel):
    small: int
    medium: int
    large: int


class StatsRouting(BaseModel):
    escalation_rate: float
    by_tier: StatsModelTiers


class StatsTokens(BaseModel):
    input: int
    output: int


class StatsSummaryBody(BaseModel):
    window: StatsWindow
    requests: StatsRequests
    cache: StatsCache
    cost: StatsCost
    latency_ms: StatsLatency
    routing: StatsRouting
    tokens: StatsTokens


class StatsBucketBody(BaseModel):
    """One time bucket.

    ``hit_ratio``, ``p95_ms`` and ``avg_ms`` are null when ``requests`` is 0. A bucket
    with no traffic has no hit ratio and no latency; reporting 0 would draw a crash to
    zero on the chart and make a quiet gateway look like a broken one. Clients must
    render null as a gap in the line, not as zero.
    """

    bucket: datetime
    requests: int
    hit_ratio: float | None
    cost_usd: float
    baseline_usd: float
    saved_usd: float
    p95_ms: float | None
    avg_ms: float | None


class StatsModelBody(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: str
    tier: str
    requests: int
    cost_usd: float
    avg_latency_ms: float
    share: float


class StatsRecentBody(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    occurred_at: datetime
    cache_tier: str
    model: str
    tier: str
    route_reason: str
    escalated: bool
    similarity: float | None
    cost_usd: float
    saved_usd: float
    latency_ms: float
    status: str


class StatsTopSaverBody(BaseModel):
    query_hash: str
    query_preview: str | None
    hits: int
    saved_usd: float
