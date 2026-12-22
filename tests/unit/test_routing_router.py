"""Router tests.

Hermetic by construction: the registry is built from literal specs rather than loaded
from ``config/pricing.yaml``, so a price correction in config can never turn into a
red test here, and the latency numbers are chosen to make the guard's behaviour
unambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import structlog

from semcache.config import RoutingSettings
from semcache.errors import BudgetExceededError, RoutingError
from semcache.routing.registry import ModelRegistry
from semcache.routing.router import DEFAULT_BUDGET_HARD_STOP_MULTIPLE, CostAwareRouter
from semcache.routing.types import ComplexitySignals, ModelSpec, RouteDecision, Router
from semcache.types import ModelTier, QuestionType, RouteReason, TenantId, Vector

TENANT = TenantId("t_router")
EMBEDDING: Vector = [0.1, 0.2, 0.3]


# ------------------------------------------------------------------------- doubles
class FixedClassifier:
    """Returns a score chosen by the test, so tier boundaries can be probed exactly."""

    def __init__(self, score: float, question_type: QuestionType = QuestionType.UNKNOWN) -> None:
        self.fixed_score = score
        self.question_type = question_type
        self.calls = 0

    async def score(
        self,
        query: str,
        *,
        context: str | None = None,
        tenant_id: TenantId | None = None,
    ) -> ComplexitySignals:
        self.calls += 1
        return ComplexitySignals(
            score=self.fixed_score,
            question_type=self.question_type,
            components={"fixed": self.fixed_score},
        )


class FakeOracle:
    """Difficulty oracle under full test control, including failure."""

    def __init__(self, value: float | None, *, error: Exception | None = None) -> None:
        self.value = value
        self.error = error
        self.calls = 0

    async def difficulty(self, embedding: Vector, *, tenant_id: TenantId, k: int) -> float | None:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.value


@dataclass
class FakeBudgetTracker:
    """Per-tenant spend with no clock and no storage."""

    budget: float = 10.0
    spent: float = 0.0
    recorded: list[tuple[str, float]] = field(default_factory=list)

    async def spent_today_usd(self, tenant_id: TenantId) -> float:
        return self.spent

    async def record_spend(self, tenant_id: TenantId, amount_usd: float) -> None:
        self.spent += amount_usd
        self.recorded.append((str(tenant_id), amount_usd))

    async def budget_usd(self, tenant_id: TenantId) -> float:
        return self.budget


def make_registry() -> ModelRegistry:
    """Three routable mock models plus an unroutable baseline from another provider."""
    specs = [
        ModelSpec(
            id="m-small",
            provider="mock",
            tier=ModelTier.SMALL,
            input_cost_per_mtok=0.10,
            output_cost_per_mtok=0.40,
            avg_latency_ms=100.0,
            quality_score=0.72,
        ),
        ModelSpec(
            id="m-medium",
            provider="mock",
            tier=ModelTier.MEDIUM,
            input_cost_per_mtok=0.30,
            output_cost_per_mtok=2.50,
            avg_latency_ms=400.0,
            quality_score=0.86,
        ),
        ModelSpec(
            id="m-large",
            provider="mock",
            tier=ModelTier.LARGE,
            input_cost_per_mtok=1.25,
            output_cost_per_mtok=10.00,
            avg_latency_ms=3_000.0,
            quality_score=0.95,
        ),
        ModelSpec(
            id="vendor-large",
            provider="gemini",
            tier=ModelTier.LARGE,
            input_cost_per_mtok=1.25,
            output_cost_per_mtok=10.00,
            avg_latency_ms=3_500.0,
        ),
    ]
    return ModelRegistry(specs, baseline_model_id="vendor-large", active_provider="mock")


def make_router(
    *,
    score: float = 0.0,
    settings: RoutingSettings | None = None,
    oracle: FakeOracle | None = None,
    budget: FakeBudgetTracker | None = None,
) -> CostAwareRouter:
    return CostAwareRouter(
        make_registry(),
        settings or RoutingSettings(),
        classifier=FixedClassifier(score),
        oracle=oracle,
        budget_tracker=budget or FakeBudgetTracker(),
    )


@pytest.fixture
def registry() -> ModelRegistry:
    return make_registry()


# --------------------------------------------------------------------- contracts
def test_router_satisfies_the_protocol(registry: ModelRegistry) -> None:
    assert isinstance(CostAwareRouter(registry, RoutingSettings()), Router)


async def test_baseline_is_always_recorded() -> None:
    """Counterfactual savings are computed downstream; without the baseline the
    dashboard's headline number cannot be produced at all."""
    for score in (0.0, 0.5, 0.95):
        decision = await make_router(score=score).route("q", tenant_id=TENANT)
        assert decision.baseline_model is not None
        assert decision.baseline_model.id == "vendor-large"


# ------------------------------------------------------------------ tier mapping
@pytest.mark.parametrize(
    ("score", "expected_model", "expected_reason"),
    [
        (0.00, "m-small", RouteReason.COMPLEXITY_LOW),
        (0.35, "m-small", RouteReason.COMPLEXITY_LOW),
        (0.351, "m-medium", RouteReason.COMPLEXITY_MEDIUM),
        (0.69, "m-medium", RouteReason.COMPLEXITY_MEDIUM),
        (0.70, "m-large", RouteReason.COMPLEXITY_HIGH),
        (1.00, "m-large", RouteReason.COMPLEXITY_HIGH),
    ],
)
async def test_tier_boundaries(
    score: float, expected_model: str, expected_reason: RouteReason
) -> None:
    decision = await make_router(score=score).route("q", tenant_id=TENANT)
    assert decision.model.id == expected_model
    assert decision.reason is expected_reason


async def test_cheapest_model_in_tier_is_chosen() -> None:
    decision = await make_router(score=0.9).route("q", tenant_id=TENANT)
    assert decision.model.id == "m-large"
    assert decision.model.provider == "mock"


# -------------------------------------------------------------------- client pin
async def test_pinned_model_wins() -> None:
    decision = await make_router(score=0.95).route("q", tenant_id=TENANT, pinned_model="m-small")
    assert decision.model.id == "m-small"
    assert decision.reason is RouteReason.CLIENT_PINNED


async def test_pin_skips_classification() -> None:
    classifier = FixedClassifier(0.95)
    router = CostAwareRouter(make_registry(), RoutingSettings(), classifier=classifier)
    await router.route("q", tenant_id=TENANT, pinned_model="m-medium")
    assert classifier.calls == 0


async def test_unknown_pinned_model_is_rejected() -> None:
    with pytest.raises(RoutingError, match="unknown pinned model"):
        await make_router().route("q", tenant_id=TENANT, pinned_model="gpt-9")


async def test_pin_to_an_unroutable_model_is_rejected() -> None:
    """In the catalogue for pricing, but not callable on the active provider."""
    with pytest.raises(RoutingError, match="not routable"):
        await make_router().route("q", tenant_id=TENANT, pinned_model="vendor-large")


async def test_pin_ignores_the_budget_guard() -> None:
    budget = FakeBudgetTracker(budget=10.0, spent=11.0)
    decision = await make_router(budget=budget).route("q", tenant_id=TENANT, pinned_model="m-large")
    assert decision.model.id == "m-large"
    assert decision.reason is RouteReason.CLIENT_PINNED


# ------------------------------------------------------------------ budget guard
async def test_budget_guard_downgrades_to_the_smallest_tier() -> None:
    budget = FakeBudgetTracker(budget=10.0, spent=10.0)
    decision = await make_router(score=0.95, budget=budget).route("q", tenant_id=TENANT)
    assert decision.model.id == "m-small"
    assert decision.reason is RouteReason.BUDGET_GUARD
    assert "budget_guard" in decision.guards_applied


async def test_budget_guard_does_not_trip_below_budget() -> None:
    budget = FakeBudgetTracker(budget=10.0, spent=9.99)
    decision = await make_router(score=0.95, budget=budget).route("q", tenant_id=TENANT)
    assert decision.model.id == "m-large"
    assert decision.guards_applied == ()


async def test_budget_hard_stop_raises() -> None:
    budget = FakeBudgetTracker(budget=10.0, spent=15.0)
    with pytest.raises(BudgetExceededError) as excinfo:
        await make_router(score=0.1, budget=budget).route("q", tenant_id=TENANT)
    assert excinfo.value.details["hard_stop_multiple"] == DEFAULT_BUDGET_HARD_STOP_MULTIPLE
    assert excinfo.value.status_code == 402


async def test_budget_degrades_before_it_refuses() -> None:
    """Between 1.0x and the hard stop the tenant is still served, just cheaply."""
    budget = FakeBudgetTracker(budget=10.0, spent=14.99)
    decision = await make_router(score=0.95, budget=budget).route("q", tenant_id=TENANT)
    assert decision.model.id == "m-small"


async def test_budget_hard_stop_multiple_is_configurable() -> None:
    router = CostAwareRouter(
        make_registry(),
        RoutingSettings(),
        classifier=FixedClassifier(0.1),
        budget_tracker=FakeBudgetTracker(budget=10.0, spent=11.0),
        budget_hard_stop_multiple=1.05,
    )
    with pytest.raises(BudgetExceededError):
        await router.route("q", tenant_id=TENANT)


def test_hard_stop_below_one_is_rejected(registry: ModelRegistry) -> None:
    with pytest.raises(ValueError, match="budget_hard_stop_multiple"):
        CostAwareRouter(registry, RoutingSettings(), budget_hard_stop_multiple=0.9)


async def test_budget_guard_can_be_disabled() -> None:
    settings = RoutingSettings(budget_guard_enabled=False)
    budget = FakeBudgetTracker(budget=10.0, spent=100.0)
    decision = await make_router(score=0.95, settings=settings, budget=budget).route(
        "q", tenant_id=TENANT
    )
    assert decision.model.id == "m-large"


async def test_non_positive_budget_means_unmetered() -> None:
    budget = FakeBudgetTracker(budget=0.0, spent=50.0)
    decision = await make_router(score=0.95, budget=budget).route("q", tenant_id=TENANT)
    assert decision.model.id == "m-large"


# ----------------------------------------------------------------- latency guard
async def test_latency_guard_steps_down_one_tier() -> None:
    decision = await make_router(score=0.95).route("q", tenant_id=TENANT, recent_p95_ms=9_000.0)
    assert decision.model.id == "m-medium"
    assert decision.reason is RouteReason.LATENCY_GUARD
    assert "latency_guard" in decision.guards_applied


async def test_latency_guard_is_quiet_below_the_threshold() -> None:
    decision = await make_router(score=0.95).route("q", tenant_id=TENANT, recent_p95_ms=1_000.0)
    assert decision.model.id == "m-large"
    assert decision.guards_applied == ()


async def test_latency_guard_without_a_measurement_is_a_no_op() -> None:
    decision = await make_router(score=0.95).route("q", tenant_id=TENANT)
    assert decision.model.id == "m-large"


async def test_latency_guard_cannot_go_below_the_smallest_tier() -> None:
    decision = await make_router(score=0.1).route("q", tenant_id=TENANT, recent_p95_ms=9_000.0)
    assert decision.model.id == "m-small"
    assert decision.reason is RouteReason.COMPLEXITY_LOW


async def test_latency_guard_can_be_disabled() -> None:
    settings = RoutingSettings(latency_guard_enabled=False)
    decision = await make_router(score=0.95, settings=settings).route(
        "q", tenant_id=TENANT, recent_p95_ms=9_000.0
    )
    assert decision.model.id == "m-large"


async def test_budget_guard_takes_precedence_over_latency_guard() -> None:
    budget = FakeBudgetTracker(budget=10.0, spent=10.0)
    decision = await make_router(score=0.95, budget=budget).route(
        "q", tenant_id=TENANT, recent_p95_ms=9_000.0
    )
    assert decision.model.id == "m-small"
    assert decision.reason is RouteReason.BUDGET_GUARD


# ------------------------------------------------------------------ neighborhood
async def test_neighborhood_difficulty_upgrades_the_tier() -> None:
    oracle = FakeOracle(1.0)
    # 0.60 alone is medium; a neighbourhood that always needed the large model pushes
    # it over large_min_score.
    decision = await make_router(score=0.60, oracle=oracle).route(
        "q", tenant_id=TENANT, embedding=EMBEDDING
    )
    assert oracle.calls == 1
    assert decision.model.id == "m-large"
    assert decision.reason is RouteReason.NEIGHBORHOOD_DIFFICULT
    assert decision.signals.neighborhood_difficulty == 1.0


async def test_neighborhood_difficulty_downgrades_the_tier() -> None:
    decision = await make_router(score=0.40, oracle=FakeOracle(0.0)).route(
        "q", tenant_id=TENANT, embedding=EMBEDDING
    )
    assert decision.model.id == "m-small"
    assert decision.reason is RouteReason.NEIGHBORHOOD_EASY


async def test_neighborhood_keeps_the_complexity_reason_when_the_tier_holds() -> None:
    decision = await make_router(score=0.90, oracle=FakeOracle(1.0)).route(
        "q", tenant_id=TENANT, embedding=EMBEDDING
    )
    assert decision.reason is RouteReason.COMPLEXITY_HIGH


async def test_oracle_returning_none_leaves_the_score_alone() -> None:
    decision = await make_router(score=0.60, oracle=FakeOracle(None)).route(
        "q", tenant_id=TENANT, embedding=EMBEDDING
    )
    assert decision.model.id == "m-medium"
    assert decision.signals.score == 0.60
    assert decision.signals.neighborhood_difficulty is None


async def test_oracle_is_skipped_without_an_embedding() -> None:
    oracle = FakeOracle(1.0)
    decision = await make_router(score=0.60, oracle=oracle).route("q", tenant_id=TENANT)
    assert oracle.calls == 0
    assert decision.model.id == "m-medium"


async def test_oracle_is_skipped_when_disabled() -> None:
    oracle = FakeOracle(1.0)
    settings = RoutingSettings(neighborhood_enabled=False)
    await make_router(score=0.60, settings=settings, oracle=oracle).route(
        "q", tenant_id=TENANT, embedding=EMBEDDING
    )
    assert oracle.calls == 0


async def test_a_sick_oracle_does_not_fail_the_request() -> None:
    """The learned signal is an optimization on top of the vector index; losing it
    must degrade routing to text-only, not return a 500."""
    from semcache.errors import CacheUnavailableError

    oracle = FakeOracle(None, error=CacheUnavailableError("redis is down"))
    decision = await make_router(score=0.60, oracle=oracle).route(
        "q", tenant_id=TENANT, embedding=EMBEDDING
    )
    assert decision.model.id == "m-medium"
    assert decision.signals.neighborhood_difficulty is None


# ----------------------------------------------------------------- kill switch
async def test_routing_disabled_returns_the_default_tier() -> None:
    settings = RoutingSettings(enabled=False, default_tier="medium")
    classifier = FixedClassifier(0.99)
    router = CostAwareRouter(make_registry(), settings, classifier=classifier)
    decision = await router.route("q", tenant_id=TENANT, embedding=EMBEDDING)
    assert decision.model.id == "m-medium"
    assert decision.reason is RouteReason.ROUTING_DISABLED
    assert classifier.calls == 0
    assert decision.baseline_model is not None


async def test_routing_disabled_ignores_the_budget_guard() -> None:
    settings = RoutingSettings(enabled=False)
    budget = FakeBudgetTracker(budget=1.0, spent=99.0)
    router = CostAwareRouter(make_registry(), settings, budget_tracker=budget)
    decision = await router.route("q", tenant_id=TENANT)
    assert decision.reason is RouteReason.ROUTING_DISABLED


# ------------------------------------------------------------------- escalation
async def test_escalate_moves_one_tier_up() -> None:
    router = make_router(score=0.1)
    decision = await router.route("q", tenant_id=TENANT)
    escalated = router.escalate(decision)
    assert escalated.model.id == "m-medium"
    assert escalated.reason is RouteReason.ESCALATED
    assert escalated.escalated_from is not None
    assert escalated.escalated_from.id == "m-small"
    assert escalated.escalated
    assert escalated.baseline_model == decision.baseline_model
    assert escalated.signals is decision.signals


async def test_escalate_at_the_top_tier_raises() -> None:
    router = make_router(score=0.95)
    decision = await router.route("q", tenant_id=TENANT)
    with pytest.raises(RoutingError, match="already at the strongest"):
        router.escalate(decision)


async def test_should_escalate_is_false_at_the_top_tier() -> None:
    """Checked before the policy so an impossible escalation cannot consume a slot in
    the rate window and throttle the escalations that are possible."""
    router = make_router(score=0.95)
    decision = await router.route("q", tenant_id=TENANT)
    assert await router.should_escalate(decision, 0.01) is False
    assert router.escalation_policy.sample_count == 0


async def test_should_escalate_delegates_to_the_policy() -> None:
    router = make_router(score=0.1)
    decision = await router.route("q", tenant_id=TENANT)
    assert await router.should_escalate(decision, 0.1) is True
    assert await router.should_escalate(decision, 0.99) is False
    assert router.escalation_rate > 0.0


async def test_escalation_preserves_guards() -> None:
    budget = FakeBudgetTracker(budget=10.0, spent=10.0)
    router = make_router(score=0.95, budget=budget)
    decision = await router.route("q", tenant_id=TENANT)
    escalated = router.escalate(decision)
    assert escalated.guards_applied == ("budget_guard",)


# ---------------------------------------------------------------------- logging
async def test_one_structured_log_line_per_decision() -> None:
    with structlog.testing.capture_logs() as logs:
        await make_router(score=0.95).route("q", tenant_id=TENANT)
    decisions = [entry for entry in logs if entry["event"] == "routing.decision"]
    assert len(decisions) == 1
    entry = decisions[0]
    assert entry["log_level"] == "info"
    # Structured fields, not an f-string blob: the dashboard aggregates on these.
    assert entry["model"] == "m-large"
    assert entry["tier"] == "large"
    assert entry["reason"] == RouteReason.COMPLEXITY_HIGH.value
    assert entry["score"] == 0.95
    assert entry["baseline_model"] == "vendor-large"


async def test_the_query_is_never_logged() -> None:
    """Queries can carry customer PII; the decision log must stay safe to ship."""
    with structlog.testing.capture_logs() as logs:
        await make_router(score=0.2).route("my secret question", tenant_id=TENANT)
    assert not any("my secret question" in str(entry) for entry in logs)


async def test_escalation_is_logged() -> None:
    router = make_router(score=0.1)
    decision = await router.route("q", tenant_id=TENANT)
    with structlog.testing.capture_logs() as logs:
        router.escalate(decision)
    assert [entry["event"] for entry in logs] == ["routing.escalated"]


# ------------------------------------------------------------------ integration
async def test_defaults_boot_with_no_collaborators(registry: ModelRegistry) -> None:
    """The gateway must route with zero infrastructure: null oracle, in-memory budget."""
    router = CostAwareRouter(registry, RoutingSettings())
    easy: RouteDecision = await router.route("What is the capital of France?", tenant_id=TENANT)
    hard = await router.route(
        "Compare and contrast the trade-offs between optimistic and pessimistic "
        "concurrency control, and evaluate which suits high write contention.",
        tenant_id=TENANT,
    )
    assert easy.model.tier is ModelTier.SMALL
    assert hard.model.tier is ModelTier.LARGE
