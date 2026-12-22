"""Shared domain types.

These are the nouns the whole system agrees on. They live here (not in any one
package) so that ``cache``, ``routing``, ``providers`` and ``telemetry`` can all
speak about the same request without importing each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, NewType

TenantId = NewType("TenantId", str)
RequestId = NewType("RequestId", str)

Vector = list[float]
"""A dense embedding. Plain floats, so it crosses process and JSON boundaries."""


def utcnow() -> datetime:
    """Timezone-aware now. Never use ``datetime.utcnow()``: it returns a naive value."""
    return datetime.now(UTC)


class CacheTier(StrEnum):
    """Where an answer came from. Ordered cheapest/fastest first."""

    LOCAL = "local"
    """L0: in-process LRU."""

    EXACT = "exact"
    """L1: Redis, normalized-query hash."""

    SEMANTIC = "semantic"
    """L2: Redis, approximate nearest neighbour over query embeddings."""

    MISS = "miss"
    """No tier served it; the model was called."""


class ModelTier(StrEnum):
    """Capability/price class. The router picks one of these, not a model id."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class RouteReason(StrEnum):
    """Why the router chose what it chose. Surfaced on the dashboard and in logs."""

    COMPLEXITY_LOW = "complexity_low"
    COMPLEXITY_MEDIUM = "complexity_medium"
    COMPLEXITY_HIGH = "complexity_high"
    NEIGHBORHOOD_DIFFICULT = "neighborhood_difficult"
    NEIGHBORHOOD_EASY = "neighborhood_easy"
    ESCALATED = "escalated"
    BUDGET_GUARD = "budget_guard"
    LATENCY_GUARD = "latency_guard"
    CLIENT_PINNED = "client_pinned"
    FALLBACK = "fallback"
    ROUTING_DISABLED = "routing_disabled"


class RequestStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    REJECTED = "rejected"


class QuestionType(StrEnum):
    """Coarse intent class. Used by the router and by the cache verification gate."""

    FACTOID = "factoid"
    """Short lookup with a single correct answer."""

    EXPLANATORY = "explanatory"
    """"Why"/"how" questions needing a paragraph."""

    REASONING = "reasoning"
    """Multi-step: compare, analyze, derive, plan."""

    SUMMARIZATION = "summarization"
    CODE = "code"
    CONVERSATIONAL = "conversational"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Usage:
    """Token accounting for a single upstream call."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True, slots=True)
class QueryRequest:
    """A normalized inbound question, after auth and validation.

    This is what flows through the pipeline. The raw HTTP body never goes deeper
    than the API layer.
    """

    request_id: RequestId
    tenant_id: TenantId
    query: str
    context: str | None = None
    """Retrieved RAG context, if the caller did its own retrieval."""

    system: str | None = None
    pinned_model: str | None = None
    """Client override. Honoured, but recorded as CLIENT_PINNED."""

    max_output_tokens: int = 1024
    temperature: float = 0.2
    no_cache: bool = False
    """Bypass lookup. Still writes on the way out unless ``no_store``."""

    no_store: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    received_at: datetime = field(default_factory=utcnow)


@dataclass(frozen=True, slots=True)
class QueryResponse:
    """The answer plus everything needed to explain and bill it."""

    request_id: RequestId
    answer: str
    model: str
    tier: ModelTier
    cache_tier: CacheTier
    usage: Usage
    cost_usd: float
    baseline_cost_usd: float
    """What this request would have cost under the naive policy: no cache, large model.
    The difference, summed, is the savings figure on the dashboard."""

    latency_ms: float
    route_reason: RouteReason
    similarity: float | None = None
    cache_ms: float = 0.0
    embed_ms: float = 0.0
    provider_ms: float = 0.0
    complexity_score: float | None = None
    escalated: bool = False
    cached_at: datetime | None = None
    warnings: tuple[str, ...] = ()

    @property
    def savings_usd(self) -> float:
        return max(0.0, self.baseline_cost_usd - self.cost_usd)

    @property
    def is_cache_hit(self) -> bool:
        return self.cache_tier is not CacheTier.MISS
