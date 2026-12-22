"""L0 cache: bounds, recency and lazy expiry.

Time is injected rather than slept on — a test that sleeps for a TTL is a test nobody
runs twice.
"""

from __future__ import annotations

import pytest

from semcache.cache.base import CacheEntry
from semcache.cache.local import LocalLRUCache
from semcache.types import ModelTier, TenantId, Usage


class FakeClock:
    """A monotonic clock the test drives by hand."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_entry(
    key: str,
    *,
    tenant: str = "t_a",
    corpus: str = "v1",
    answer: str = "answer",
) -> CacheEntry:
    return CacheEntry(
        key=key,
        tenant_id=TenantId(tenant),
        query=f"query for {key}",
        normalized_query=f"query for {key}",
        answer=answer,
        model="mock-small",
        tier=ModelTier.SMALL,
        usage=Usage(input_tokens=10, output_tokens=5),
        cost_usd=0.0001,
        corpus_version=corpus,
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def test_put_then_get_returns_the_entry(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))

    found = cache.get("k1")

    assert found is not None
    assert found.answer == "answer"
    assert cache.hits == 1
    assert cache.misses == 0


def test_missing_key_counts_a_miss(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)

    assert cache.get("nope") is None
    assert cache.misses == 1


def test_evicts_least_recently_used_not_least_recently_inserted(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=2, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))
    cache.put("k2", make_entry("k2"))

    cache.get("k1")  # k1 becomes most-recently-used, so k2 is the eviction target
    cache.put("k3", make_entry("k3"))

    assert len(cache) == 2
    assert cache.get("k1") is not None
    assert cache.get("k2") is None
    assert cache.get("k3") is not None
    assert cache.evictions == 1


def test_entry_expires_on_read_after_its_ttl(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=10, clock=clock)
    cache.put("k1", make_entry("k1"))

    clock.advance(9.9)
    assert cache.get("k1") is not None

    clock.advance(0.2)
    assert cache.get("k1") is None
    assert cache.expirations == 1
    assert len(cache) == 0


def test_explicit_ttl_overrides_the_default(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=600, clock=clock)
    cache.put("k1", make_entry("k1"), ttl_s=5)

    clock.advance(6)

    assert cache.get("k1") is None


def test_non_positive_ttl_stores_nothing(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))

    cache.put("k1", make_entry("k1"), ttl_s=0)

    assert cache.get("k1") is None


def test_contains_does_not_disturb_recency_or_counters(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=2, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))
    cache.put("k2", make_entry("k2"))

    assert "k1" in cache
    assert cache.hits == 0

    cache.put("k3", make_entry("k3"))

    # k1 was merely probed, so it is still the LRU entry and still the one evicted.
    assert "k1" not in cache
    assert "k2" in cache


def test_expired_entry_is_not_contained(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=5, clock=clock)
    cache.put("k1", make_entry("k1"))

    clock.advance(10)

    assert "k1" not in cache


def test_invalidate_single_key(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))

    assert cache.invalidate("k1") is True
    assert cache.invalidate("k1") is False


def test_invalidate_tenant_leaves_other_tenants_alone(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=8, default_ttl_s=60, clock=clock)
    cache.put("a1", make_entry("a1", tenant="t_a"))
    cache.put("a2", make_entry("a2", tenant="t_a"))
    cache.put("b1", make_entry("b1", tenant="t_b"))

    removed = cache.invalidate_tenant(TenantId("t_a"))

    assert removed == 2
    assert cache.get("b1") is not None


def test_invalidate_corpus_only_drops_that_version(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=8, default_ttl_s=60, clock=clock)
    cache.put("old", make_entry("old", corpus="v1"))
    cache.put("new", make_entry("new", corpus="v2"))

    removed = cache.invalidate_corpus(TenantId("t_a"), "v1")

    assert removed == 1
    assert cache.get("old") is None
    assert cache.get("new") is not None


def test_clear_empties_the_map_but_keeps_counters(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))
    cache.get("k1")

    cache.clear()

    assert len(cache) == 0
    assert cache.hits == 1


def test_stats_report_size_and_hit_rate(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)
    cache.put("k1", make_entry("k1"))
    cache.get("k1")
    cache.get("missing")

    stats = cache.stats()

    assert stats["entries"] == 1
    assert stats["max_entries"] == 4
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == pytest.approx(0.5)


def test_hit_rate_is_zero_before_any_traffic(clock: FakeClock) -> None:
    cache = LocalLRUCache(max_entries=4, default_ttl_s=60, clock=clock)

    assert cache.stats()["hit_rate"] == 0.0


@pytest.mark.parametrize(("max_entries", "ttl"), [(0, 60), (-1, 60), (4, 0), (4, -5)])
def test_rejects_nonsense_configuration(max_entries: int, ttl: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        LocalLRUCache(max_entries=max_entries, default_ttl_s=ttl)
