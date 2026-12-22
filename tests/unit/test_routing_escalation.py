"""Escalation policy, budget tracker and difficulty oracle tests.

These three are the subsystem's safety rails: the first two decide how much money the
gateway is allowed to spend when things go wrong upstream, and the third decides how
much it trusts its own history. All are driven here with injected clocks and fakes --
no Redis, no Postgres, no wall-clock sleeping.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from semcache.config import RoutingSettings
from semcache.routing.difficulty import (
    NeighborhoodDifficultyOracle,
    NullDifficultyOracle,
)
from semcache.routing.escalation import EscalationPolicy, InMemoryBudgetTracker
from semcache.routing.types import BudgetTracker, DifficultyOracle
from semcache.types import ModelTier, TenantId, Vector

TENANT = TenantId("t_a")
OTHER = TenantId("t_b")
EMBEDDING: Vector = [0.4, 0.5, 0.6]


class FakeClock:
    """Hand-cranked time. Sleeping in tests buys nothing but flakiness."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 23, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


class RecordingSearch:
    """Stands in for the cache's vector index."""

    def __init__(self, rows: Sequence[tuple[Mapping[str, Any], float]]) -> None:
        self.rows = list(rows)
        self.calls: list[tuple[int, TenantId]] = []

    async def __call__(
        self, embedding: Vector, tenant_id: TenantId, k: int
    ) -> Sequence[tuple[Mapping[str, Any], float]]:
        self.calls.append((k, tenant_id))
        return self.rows[:k]


def neighbors(
    *outcomes: tuple[str, float], escalated: bool = False
) -> list[tuple[Mapping[str, Any], float]]:
    return [({"tier": tier, "escalated": escalated}, sim) for tier, sim in outcomes]


# =========================================================== EscalationPolicy
@pytest.fixture
def settings() -> RoutingSettings:
    return RoutingSettings()


async def test_weak_answer_escalates(settings: RoutingSettings) -> None:
    policy = EscalationPolicy(settings)
    assert await policy.should_escalate(0.10) is True


async def test_confident_answer_does_not_escalate(settings: RoutingSettings) -> None:
    policy = EscalationPolicy(settings)
    assert await policy.should_escalate(0.99) is False


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [(0.0, True), (0.54, True), (0.55, False), (0.56, False), (1.0, False)],
)
async def test_threshold_boundary(
    settings: RoutingSettings, confidence: float, expected: bool
) -> None:
    policy = EscalationPolicy(settings)
    assert await policy.should_escalate(confidence) is expected


async def test_unknown_confidence_does_not_escalate(settings: RoutingSettings) -> None:
    """ "Unknown" is not "bad". If the confidence scorer goes dark, treating its silence
    as a failing grade would escalate every single request."""
    policy = EscalationPolicy(settings)
    for _ in range(10):
        assert await policy.should_escalate(None) is False
    assert policy.current_rate == 0.0


async def test_disabled_policy_never_escalates() -> None:
    policy = EscalationPolicy(RoutingSettings(escalation_enabled=False))
    assert await policy.should_escalate(0.0) is False
    assert policy.sample_count == 0


async def test_rate_ceiling_stops_escalating(settings: RoutingSettings) -> None:
    """A bad day upstream must not double the bill."""
    policy = EscalationPolicy(settings)
    results = [await policy.should_escalate(0.01) for _ in range(10)]
    assert results[:3] == [True, True, True]
    assert results[3] is False
    # The window keeps regulating rather than latching shut: as refusals dilute it an
    # occasional escalation is let through, but the share stays pinned near the cap.
    assert sum(results) <= 4


async def test_rate_stays_near_the_ceiling_over_a_long_run(
    settings: RoutingSettings,
) -> None:
    policy = EscalationPolicy(settings)
    for _ in range(400):
        await policy.should_escalate(0.01)
    # The smoothing prior allows a small cold-start burst above the ceiling; it must
    # stay bounded rather than compounding.
    allowance = 3
    assert policy.escalation_count <= settings.max_escalation_rate * policy.sample_count + allowance
    assert policy.current_rate <= settings.max_escalation_rate + 0.02


async def test_ceiling_reopens_as_healthy_traffic_returns(settings: RoutingSettings) -> None:
    policy = EscalationPolicy(settings)
    while await policy.should_escalate(0.01):
        pass
    assert await policy.should_escalate(0.01) is False
    for _ in range(60):  # healthy answers dilute the window
        await policy.should_escalate(0.99)
    assert await policy.should_escalate(0.01) is True


async def test_zero_prior_jams_the_breaker_from_cold(settings: RoutingSettings) -> None:
    """Documents why the smoothing prior exists: with n=1 the first escalation reads
    as a 100% rate and the ceiling never opens."""
    policy = EscalationPolicy(settings, prior_samples=0)
    assert await policy.should_escalate(0.01) is False


async def test_window_expires_old_samples(settings: RoutingSettings) -> None:
    clock = FakeClock()
    policy = EscalationPolicy(settings, window_s=60.0, clock=clock)
    for _ in range(5):
        await policy.should_escalate(0.01)
    assert policy.sample_count == 5

    clock.advance(seconds=120)
    await policy.should_escalate(0.99)
    assert policy.sample_count == 1
    assert policy.escalation_count == 0


async def test_window_is_bounded_by_count(settings: RoutingSettings) -> None:
    policy = EscalationPolicy(settings, max_samples=10)
    for _ in range(50):
        await policy.should_escalate(0.99)
    assert policy.sample_count == 10


async def test_metrics_are_exposed(settings: RoutingSettings) -> None:
    policy = EscalationPolicy(settings)
    assert policy.current_rate == 0.0
    await policy.should_escalate(0.01)
    await policy.should_escalate(0.99)
    assert policy.sample_count == 2
    assert policy.escalation_count == 1
    assert policy.current_rate == pytest.approx(0.5)


async def test_concurrent_decisions_respect_the_ceiling(settings: RoutingSettings) -> None:
    policy = EscalationPolicy(settings)
    results = await asyncio.gather(*(policy.should_escalate(0.01) for _ in range(50)))
    assert policy.sample_count == 50
    assert sum(results) == policy.escalation_count
    assert policy.escalation_count <= settings.max_escalation_rate * 50 + 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"window_s": 0.0}, "window_s"),
        ({"max_samples": 0}, "max_samples"),
        ({"prior_samples": -1}, "prior_samples"),
    ],
)
def test_invalid_policy_configuration(
    settings: RoutingSettings, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        EscalationPolicy(settings, **kwargs)


# ======================================================== InMemoryBudgetTracker
def test_tracker_satisfies_the_protocol() -> None:
    assert isinstance(InMemoryBudgetTracker(default_daily_budget_usd=10.0), BudgetTracker)


async def test_spend_starts_empty() -> None:
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0)
    assert await tracker.spent_today_usd(TENANT) == 0.0
    assert await tracker.budget_usd(TENANT) == 10.0


async def test_spend_accumulates() -> None:
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0)
    await tracker.record_spend(TENANT, 0.25)
    await tracker.record_spend(TENANT, 0.75)
    assert await tracker.spent_today_usd(TENANT) == pytest.approx(1.0)


async def test_tenants_are_isolated() -> None:
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0)
    await tracker.record_spend(TENANT, 5.0)
    assert await tracker.spent_today_usd(OTHER) == 0.0


async def test_spend_rolls_at_utc_midnight() -> None:
    clock = FakeClock(datetime(2026, 12, 23, 23, 59, tzinfo=UTC))
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0, clock=clock)
    await tracker.record_spend(TENANT, 9.0)
    assert await tracker.spent_today_usd(TENANT) == 9.0

    clock.advance(minutes=2)  # now 2026-12-24 00:01 UTC
    assert await tracker.spent_today_usd(TENANT) == 0.0


async def test_roll_is_lazy_not_scheduled() -> None:
    """A process idle across midnight still reads a correct, empty day without any
    background task having run."""
    clock = FakeClock(datetime(2026, 12, 23, 10, 0, tzinfo=UTC))
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0, clock=clock)
    await tracker.record_spend(TENANT, 4.0)
    clock.advance(days=3)
    await tracker.record_spend(TENANT, 1.0)
    assert await tracker.spent_today_usd(TENANT) == pytest.approx(1.0)


async def test_per_tenant_budget_overrides() -> None:
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0, overrides={TENANT: 100.0})
    assert await tracker.budget_usd(TENANT) == 100.0
    assert await tracker.budget_usd(OTHER) == 10.0
    await tracker.set_budget_usd(OTHER, 42.0)
    assert await tracker.budget_usd(OTHER) == 42.0


async def test_negative_spend_is_rejected() -> None:
    """A negative cost is a pricing bug; crediting it would hide both the bug and the
    overspend it is masking."""
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0)
    with pytest.raises(ValueError, match="amount_usd"):
        await tracker.record_spend(TENANT, -1.0)


def test_negative_budget_is_rejected() -> None:
    with pytest.raises(ValueError, match="default_daily_budget_usd"):
        InMemoryBudgetTracker(default_daily_budget_usd=-1.0)


async def test_concurrent_spend_is_not_lost() -> None:
    tracker = InMemoryBudgetTracker(default_daily_budget_usd=10.0)
    await asyncio.gather(*(tracker.record_spend(TENANT, 0.01) for _ in range(200)))
    assert await tracker.spent_today_usd(TENANT) == pytest.approx(2.0)


# =================================================== NeighborhoodDifficultyOracle
def test_oracles_satisfy_the_protocol() -> None:
    assert isinstance(NullDifficultyOracle(), DifficultyOracle)
    assert isinstance(NeighborhoodDifficultyOracle(RecordingSearch([])), DifficultyOracle)


async def test_null_oracle_always_returns_none() -> None:
    assert await NullDifficultyOracle().difficulty(EMBEDDING, tenant_id=TENANT, k=10) is None


async def test_all_large_neighborhood_is_maximally_difficult() -> None:
    search = RecordingSearch(neighbors(("large", 0.95), ("large", 0.92), ("large", 0.90)))
    oracle = NeighborhoodDifficultyOracle(search)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) == pytest.approx(1.0)
    assert search.calls == [(10, TENANT)]


async def test_all_small_neighborhood_is_easy() -> None:
    search = RecordingSearch(neighbors(("small", 0.95), ("small", 0.92), ("small", 0.90)))
    oracle = NeighborhoodDifficultyOracle(search)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) == pytest.approx(0.0)


async def test_medium_tier_counts_partially() -> None:
    search = RecordingSearch(neighbors(("medium", 0.9), ("medium", 0.9), ("medium", 0.9)))
    oracle = NeighborhoodDifficultyOracle(search)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) == pytest.approx(0.5)


async def test_escalation_is_the_strongest_evidence() -> None:
    """A neighbour that was answered cheaply and then had to be redone is the clearest
    signal there is, whatever tier the record ended up naming."""
    rows: list[tuple[Mapping[str, Any], float]] = [
        ({"tier": "small", "escalated": True}, 0.95),
        ({"tier": "small", "escalated": True}, 0.94),
        ({"tier": "small", "escalated": True}, 0.93),
    ]
    oracle = NeighborhoodDifficultyOracle(RecordingSearch(rows))
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=5) == pytest.approx(1.0)


async def test_similarity_weighting_favours_near_duplicates() -> None:
    close = RecordingSearch(neighbors(("large", 1.0), ("small", 0.80), ("small", 0.80)))
    far = RecordingSearch(neighbors(("large", 0.80), ("small", 1.0), ("small", 1.0)))
    oracle_close = NeighborhoodDifficultyOracle(close)
    oracle_far = NeighborhoodDifficultyOracle(far)
    near_duplicate = await oracle_close.difficulty(EMBEDDING, tenant_id=TENANT, k=5)
    drifted = await oracle_far.difficulty(EMBEDDING, tenant_id=TENANT, k=5)
    assert near_duplicate is not None
    assert drifted is not None
    assert near_duplicate > drifted


async def test_thin_history_returns_none_not_a_guess() -> None:
    """A fabricated 0.5 is indistinguishable from a measured 0.5 downstream."""
    search = RecordingSearch(neighbors(("large", 0.95), ("large", 0.92)))
    oracle = NeighborhoodDifficultyOracle(search, min_neighbors=3)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) is None


async def test_no_history_returns_none() -> None:
    oracle = NeighborhoodDifficultyOracle(RecordingSearch([]))
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) is None


async def test_distant_neighbours_are_not_evidence() -> None:
    search = RecordingSearch(neighbors(("large", 0.50), ("large", 0.40), ("large", 0.30)))
    oracle = NeighborhoodDifficultyOracle(search, min_similarity=0.75)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) is None


async def test_unparseable_records_are_skipped() -> None:
    """Index records are external data and may come from an older build."""
    rows: list[tuple[Mapping[str, Any], float]] = [
        ({"tier": "enormous"}, 0.95),
        ({}, 0.94),
        ({"tier": "large"}, 0.93),
        ({"tier": "large"}, 0.92),
        ({"tier": "large"}, 0.91),
    ]
    oracle = NeighborhoodDifficultyOracle(RecordingSearch(rows), min_neighbors=3)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) == pytest.approx(1.0)


async def test_unparseable_records_can_leave_too_little_evidence() -> None:
    rows: list[tuple[Mapping[str, Any], float]] = [
        ({"tier": "enormous"}, 0.95),
        ({}, 0.94),
        ({"tier": "large"}, 0.93),
    ]
    oracle = NeighborhoodDifficultyOracle(RecordingSearch(rows), min_neighbors=3)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) is None


async def test_alternate_metadata_keys_are_accepted() -> None:
    rows: list[tuple[Mapping[str, Any], float]] = [
        ({"model_tier": "large"}, 0.95),
        ({"model_tier": "large"}, 0.94),
        ({"model_tier": "small", "was_escalated": True}, 0.93),
    ]
    oracle = NeighborhoodDifficultyOracle(RecordingSearch(rows))
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) == pytest.approx(1.0)


async def test_k_is_honoured() -> None:
    search = RecordingSearch(neighbors(*[("large", 0.9)] * 10))
    oracle = NeighborhoodDifficultyOracle(search)
    await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=4)
    assert search.calls == [(4, TENANT)]


async def test_degenerate_inputs_short_circuit() -> None:
    search = RecordingSearch(neighbors(("large", 0.95)))
    oracle = NeighborhoodDifficultyOracle(search)
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=0) is None
    assert await oracle.difficulty([], tenant_id=TENANT, k=5) is None
    assert search.calls == []


def test_min_neighbors_must_be_positive() -> None:
    with pytest.raises(ValueError, match="min_neighbors"):
        NeighborhoodDifficultyOracle(RecordingSearch([]), min_neighbors=0)


async def test_custom_tier_difficulty_table() -> None:
    search = RecordingSearch(neighbors(("medium", 0.9), ("medium", 0.9), ("medium", 0.9)))
    oracle = NeighborhoodDifficultyOracle(
        search,
        tier_difficulty={ModelTier.SMALL: 0.0, ModelTier.MEDIUM: 0.9, ModelTier.LARGE: 1.0},
    )
    assert await oracle.difficulty(EMBEDDING, tenant_id=TENANT, k=10) == pytest.approx(0.9)
