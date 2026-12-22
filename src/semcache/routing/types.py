"""Routing contracts: model catalogue, complexity signals and the decision record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from semcache.types import ModelTier, QuestionType, RouteReason, TenantId, Usage


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One concrete model and what it costs.

    Prices are per *million* tokens and live in ``config/pricing.yaml`` so they can be
    corrected without a code change — a stale constant here silently corrupts every
    savings figure on the dashboard.
    """

    id: str
    provider: str
    tier: ModelTier
    input_cost_per_mtok: float
    output_cost_per_mtok: float
    max_output_tokens: int = 8192
    context_window: int = 1_000_000
    avg_latency_ms: float = 1_000.0
    quality_score: float = 0.5
    """Relative answer quality in [0, 1], measured by the eval suite — not vendor marketing."""

    enabled: bool = True

    def cost_for(self, usage: Usage) -> float:
        """Cost of one call, in USD."""
        return (
            usage.input_tokens * self.input_cost_per_mtok
            + usage.output_tokens * self.output_cost_per_mtok
        ) / 1_000_000


@dataclass(frozen=True, slots=True)
class ComplexitySignals:
    """Why the classifier scored a query the way it did. Explainability is not optional:
    an unexplainable routing decision cannot be debugged in production."""

    score: float
    """Final complexity in [0, 1]. Higher means "needs a stronger model"."""

    question_type: QuestionType = QuestionType.UNKNOWN
    query_tokens: int = 0
    context_tokens: int = 0
    reasoning_markers: tuple[str, ...] = ()
    entity_count: int = 0
    neighborhood_difficulty: float | None = None
    """Learned signal: how the k nearest past queries actually went. ``None`` if unavailable."""

    components: dict[str, float] = field(default_factory=dict)
    """Per-feature contributions, for the dashboard's "why this model" panel."""


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """The chosen model and the full justification."""

    model: ModelSpec
    reason: RouteReason
    signals: ComplexitySignals
    guards_applied: tuple[str, ...] = ()
    escalated_from: ModelSpec | None = None
    baseline_model: ModelSpec | None = None
    """The model the naive policy would have used. Drives counterfactual cost accounting."""

    @property
    def tier(self) -> ModelTier:
        return self.model.tier

    @property
    def escalated(self) -> bool:
        return self.escalated_from is not None


@runtime_checkable
class ComplexityClassifier(Protocol):
    """Scores how hard a query is, in [0, 1]."""

    async def score(
        self, query: str, *, context: str | None = None, tenant_id: TenantId | None = None
    ) -> ComplexitySignals: ...


@runtime_checkable
class Router(Protocol):
    """Picks a model for a query, subject to budget and latency guards."""

    async def route(
        self,
        query: str,
        *,
        tenant_id: TenantId,
        context: str | None = None,
        pinned_model: str | None = None,
    ) -> RouteDecision: ...

    async def should_escalate(self, decision: RouteDecision, confidence: float | None) -> bool:
        """True if a cheap answer looked too weak to serve and a retry on a stronger
        model is justified. Must respect the global escalation-rate ceiling."""
        ...

    def escalate(self, decision: RouteDecision) -> RouteDecision:
        """Return a new decision one tier up. Raises if already at the top."""
        ...


@runtime_checkable
class DifficultyOracle(Protocol):
    """Supplies the learned ``neighborhood_difficulty`` signal.

    Backed by the same vector index the cache uses: look up the k most similar past
    queries and report how often the small model's answer had to be escalated.
    """

    async def difficulty(
        self, embedding: list[float], *, tenant_id: TenantId, k: int
    ) -> float | None: ...


@runtime_checkable
class BudgetTracker(Protocol):
    """Per-tenant spend accounting for the budget guard."""

    async def spent_today_usd(self, tenant_id: TenantId) -> float: ...

    async def record_spend(self, tenant_id: TenantId, amount_usd: float) -> None: ...

    async def budget_usd(self, tenant_id: TenantId) -> float: ...
