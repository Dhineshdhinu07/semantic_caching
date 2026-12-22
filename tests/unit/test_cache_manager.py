"""Orchestration: tier precedence, the correctness gate, and never failing a request.

Everything here runs against :class:`InMemoryBackend` and a local fake embedder, so
the suite needs no Redis, no model weights and no network. The embedder is scripted
where a test needs an exact similarity and hash-based otherwise.
"""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Sequence
from typing import Any

import pytest

from semcache.cache.base import CacheBackend, CacheEntry
from semcache.cache.local import LocalLRUCache
from semcache.cache.manager import CacheManager, StoreResult
from semcache.cache.memory import InMemoryBackend, cosine_similarity
from semcache.cache.policy import DEFAULT_VOLATILE_TTL_S, DefaultAdmissionPolicy
from semcache.cache.verify import SemanticVerifier
from semcache.config import Settings
from semcache.embeddings.base import Embedder
from semcache.errors import CacheUnavailableError, EmbeddingError
from semcache.types import CacheTier, ModelTier, TenantId, Usage, Vector

DIM = 8
TENANT_A = TenantId("t_a")
TENANT_B = TenantId("t_b")

RESET_QUERY = "How do I reset my password?"
RESET_PARAPHRASE = "What is the process to reset my password?"
REFUND_500 = "What is the refund policy for orders over $500?"
REFUND_50 = "What is the refund policy for orders over $50?"


def vector_at(cosine: float) -> Vector:
    """A unit vector whose cosine similarity to :data:`BASE` is ``cosine``."""
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return [cosine, sine, *([0.0] * (DIM - 2))]


BASE: Vector = vector_at(1.0)


class FakeEmbedder:
    """Deterministic stand-in for the real embedder.

    Defined here rather than imported so this suite never depends on the embeddings
    package's progress, and so a test can pin an exact similarity between two queries.
    """

    name = "fake"
    dimensions = DIM

    def __init__(self, scripted: dict[str, Vector] | None = None) -> None:
        self.scripted = dict(scripted or {})
        self.calls = 0
        self.fail = False

    async def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += len(texts)
        if self.fail:
            raise EmbeddingError("embedding backend is down")
        return [self._vector(text) for text in texts]

    async def embed_one(self, text: str) -> Vector:
        return (await self.embed([text]))[0]

    async def warmup(self) -> None:
        return

    async def aclose(self) -> None:
        return

    def _vector(self, text: str) -> Vector:
        if text in self.scripted:
            return list(self.scripted[text])
        # Hashed bag of words: stable across processes (unlike hash()), and similar
        # texts land near each other, which is all the untuned tests need.
        values = [0.0] * DIM
        for token in re.findall(r"[a-z0-9$]+", text.lower()):
            values[zlib.crc32(token.encode()) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]


class ExplodingBackend:
    """A backend in total outage. Every call fails the way a dead Redis fails."""

    name = "exploding"

    def __init__(self) -> None:
        self.calls = 0

    def _boom(self) -> CacheUnavailableError:
        self.calls += 1
        return CacheUnavailableError("redis is down")

    async def get_exact(self, tenant_id: TenantId, key: str) -> CacheEntry | None:
        raise self._boom()

    async def search_semantic(
        self, tenant_id: TenantId, embedding: Vector, *, top_k: int, corpus_version: str
    ) -> list[tuple[CacheEntry, float]]:
        raise self._boom()

    async def put(self, entry: CacheEntry, *, ttl_s: int) -> None:
        raise self._boom()

    async def touch(self, tenant_id: TenantId, key: str) -> None:
        raise self._boom()

    async def invalidate(
        self, tenant_id: TenantId, *, key: str | None = None, corpus_version: str | None = None
    ) -> int:
        raise self._boom()

    async def stats(self, tenant_id: TenantId | None = None) -> dict[str, Any]:
        raise self._boom()

    async def health(self) -> bool:
        return False

    async def aclose(self) -> None:
        return


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def tune(settings: Settings, **cache: Any) -> Settings:
    """A copy of ``settings`` with the named cache fields overridden."""
    return settings.model_copy(update={"cache": settings.cache.model_copy(update=cache)})


def make_manager(
    settings: Settings,
    *,
    backend: CacheBackend | None = None,
    embedder: FakeEmbedder | None = None,
    local: LocalLRUCache | None = None,
) -> CacheManager:
    return CacheManager(
        embedder=embedder or FakeEmbedder(),
        backend=backend or InMemoryBackend(),
        verifier=SemanticVerifier(settings.cache),
        policy=DefaultAdmissionPolicy(settings.cache),
        settings=settings,
        local=local,
    )


async def store_answer(
    manager: CacheManager,
    query: str,
    *,
    tenant: TenantId = TENANT_A,
    answer: str = "Open Settings, then Security, then Reset.",
    **kwargs: Any,
) -> StoreResult:
    return await manager.store(
        tenant_id=tenant,
        query=query,
        answer=answer,
        model="mock-small",
        tier=ModelTier.SMALL,
        usage=Usage(input_tokens=12, output_tokens=40),
        cost_usd=0.0004,
        **kwargs,
    )


# ------------------------------------------------------------ tier precedence
async def test_store_then_lookup_is_served_by_the_local_tier(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY)

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.tier is CacheTier.LOCAL
    assert lookup.hit is not None
    assert lookup.hit.served
    assert manager.counters.local_hits == 1
    assert manager.counters.exact_hits == 0


async def test_a_second_process_is_served_by_the_exact_tier(settings: Settings) -> None:
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend)
    reader = make_manager(settings, backend=backend)  # separate process, cold L0
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.tier is CacheTier.EXACT
    assert lookup.tiers_consulted == (CacheTier.LOCAL, CacheTier.EXACT)
    assert reader.counters.exact_hits == 1


async def test_exact_tier_matches_through_normalization(settings: Settings) -> None:
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend)
    reader = make_manager(settings, backend=backend)
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query="  how do I RESET my password  ")

    assert lookup.tier is CacheTier.EXACT


async def test_paraphrase_is_served_by_the_semantic_tier(settings: Settings) -> None:
    embedder = FakeEmbedder({RESET_QUERY: BASE, RESET_PARAPHRASE: vector_at(0.97)})
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend, embedder=embedder)
    reader = make_manager(settings, backend=backend, embedder=embedder)
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query=RESET_PARAPHRASE)

    assert lookup.tier is CacheTier.SEMANTIC
    assert lookup.hit is not None
    assert lookup.hit.similarity == pytest.approx(0.97)
    assert lookup.hit.verification is not None
    assert lookup.hit.verification.passed
    assert reader.counters.semantic_hits == 1


async def test_semantic_hit_is_promoted_into_the_local_tier(settings: Settings) -> None:
    embedder = FakeEmbedder({RESET_QUERY: BASE, RESET_PARAPHRASE: vector_at(0.97)})
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend, embedder=embedder)
    reader = make_manager(settings, backend=backend, embedder=embedder)
    await store_answer(writer, RESET_QUERY)

    await reader.lookup(tenant_id=TENANT_A, query=RESET_PARAPHRASE)
    second = await reader.lookup(tenant_id=TENANT_A, query=RESET_PARAPHRASE)

    assert second.tier is CacheTier.LOCAL
    assert reader.counters.semantic_hits == 1


async def test_cold_lookup_consults_every_enabled_tier(settings: Settings) -> None:
    manager = make_manager(settings)

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.hit is None
    assert lookup.tier is CacheTier.MISS
    assert lookup.tiers_consulted == (CacheTier.LOCAL, CacheTier.EXACT, CacheTier.SEMANTIC)
    assert manager.counters.misses == 1


# ----------------------------------------------------------------- threshold
async def test_candidate_at_the_threshold_is_served(settings: Settings) -> None:
    similarity = cosine_similarity(vector_at(0.93), BASE)
    tuned = tune(settings, similarity_threshold=similarity)
    embedder = FakeEmbedder({RESET_QUERY: BASE, RESET_PARAPHRASE: vector_at(0.93)})
    backend = InMemoryBackend()
    writer = make_manager(tuned, backend=backend, embedder=embedder)
    reader = make_manager(tuned, backend=backend, embedder=embedder)
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query=RESET_PARAPHRASE)

    assert lookup.tier is CacheTier.SEMANTIC


async def test_candidate_just_below_the_threshold_is_a_miss(settings: Settings) -> None:
    similarity = cosine_similarity(vector_at(0.93), BASE)
    tuned = tune(settings, similarity_threshold=similarity + 0.001)
    embedder = FakeEmbedder({RESET_QUERY: BASE, RESET_PARAPHRASE: vector_at(0.93)})
    backend = InMemoryBackend()
    writer = make_manager(tuned, backend=backend, embedder=embedder)
    reader = make_manager(tuned, backend=backend, embedder=embedder)
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query=RESET_PARAPHRASE)

    assert lookup.hit is None
    assert reader.counters.below_threshold == 1
    assert reader.counters.verification_rejects == 0


# -------------------------------------------------------------- verification
async def test_near_miss_candidate_is_rejected_and_recorded(settings: Settings) -> None:
    embedder = FakeEmbedder({REFUND_500: BASE, REFUND_50: vector_at(0.995)})
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend, embedder=embedder)
    reader = make_manager(settings, backend=backend, embedder=embedder)
    await store_answer(writer, REFUND_500, answer="Full refund above $500.")

    lookup = await reader.lookup(tenant_id=TENANT_A, query=REFUND_50)

    assert lookup.hit is None, "a $50 question must not be served the $500 answer"
    assert len(lookup.rejected) == 1
    rejected = lookup.rejected[0]
    assert rejected.verification is not None
    assert not rejected.served
    assert "numeric mismatch" in (rejected.verification.reason or "")
    assert reader.counters.verification_rejects == 1


async def test_rejection_does_not_stop_a_later_candidate_from_being_served(
    settings: Settings,
) -> None:
    embedder = FakeEmbedder(
        {
            REFUND_500: vector_at(0.99),
            REFUND_50: BASE,
            "For orders over $50, what is the refund policy?": vector_at(0.98),
        }
    )
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend, embedder=embedder)
    reader = make_manager(settings, backend=backend, embedder=embedder)
    await store_answer(writer, REFUND_500, answer="Full refund above $500.")
    await store_answer(
        writer, "For orders over $50, what is the refund policy?", answer="Store credit over $50."
    )

    lookup = await reader.lookup(tenant_id=TENANT_A, query=REFUND_50)

    assert lookup.tier is CacheTier.SEMANTIC
    assert lookup.hit is not None
    assert lookup.hit.entry.answer == "Store credit over $50."
    assert len(lookup.rejected) == 1


# -------------------------------------------------------------- shadow mode
async def test_shadow_mode_records_the_hit_but_serves_a_miss(settings: Settings) -> None:
    tuned = tune(settings, shadow_mode=True)
    embedder = FakeEmbedder({RESET_QUERY: BASE, RESET_PARAPHRASE: vector_at(0.97)})
    backend = InMemoryBackend()
    writer = make_manager(tuned, backend=backend, embedder=embedder)
    reader = make_manager(tuned, backend=backend, embedder=embedder)
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query=RESET_PARAPHRASE)

    assert lookup.hit is None
    assert lookup.tier is CacheTier.MISS
    assert lookup.shadow_hit is not None
    assert lookup.shadow_hit.tier is CacheTier.SEMANTIC
    assert lookup.shadow_hit.entry.query == RESET_QUERY
    assert reader.counters.shadow_hits == 1
    assert reader.counters.semantic_hits == 0
    assert reader.counters.misses == 1


async def test_shadow_mode_leaves_the_exact_tier_enforcing(settings: Settings) -> None:
    tuned = tune(settings, shadow_mode=True)
    backend = InMemoryBackend()
    writer = make_manager(tuned, backend=backend)
    reader = make_manager(tuned, backend=backend)
    await store_answer(writer, RESET_QUERY)

    lookup = await reader.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.tier is CacheTier.EXACT


# ---------------------------------------------------------- tenant isolation
async def test_another_tenant_never_sees_the_exact_entry(settings: Settings) -> None:
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend)
    reader = make_manager(settings, backend=backend)
    await store_answer(writer, RESET_QUERY, tenant=TENANT_A)

    lookup = await reader.lookup(tenant_id=TENANT_B, query=RESET_QUERY)

    assert lookup.hit is None


async def test_another_tenant_never_sees_a_semantic_neighbour(settings: Settings) -> None:
    embedder = FakeEmbedder({RESET_QUERY: BASE, RESET_PARAPHRASE: vector_at(0.999)})
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend, embedder=embedder)
    reader = make_manager(settings, backend=backend, embedder=embedder)
    await store_answer(writer, RESET_QUERY, tenant=TENANT_A)

    lookup = await reader.lookup(tenant_id=TENANT_B, query=RESET_PARAPHRASE)

    assert lookup.hit is None, "cross-tenant leakage is a security incident"
    assert lookup.rejected == ()


async def test_backend_search_is_scoped_to_the_tenant(settings: Settings) -> None:
    backend = InMemoryBackend()
    manager = make_manager(settings, backend=backend)
    await store_answer(manager, RESET_QUERY, tenant=TENANT_A)

    results = await backend.search_semantic(TENANT_B, BASE, top_k=10, corpus_version="v1")

    assert results == []


# ------------------------------------------------------------- invalidation
async def test_invalidate_by_key_drops_both_tiers(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY)
    key = manager.key_for(TENANT_A, RESET_QUERY)

    removed = await manager.invalidate(TENANT_A, key=key)

    assert removed == 1
    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).hit is None


async def test_invalidate_by_corpus_version_clears_that_corpus_only(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY, corpus_version="v1")
    await store_answer(manager, REFUND_500, corpus_version="v2", answer="Full refund.")

    removed = await manager.invalidate(TENANT_A, corpus_version="v1")

    assert removed == 1
    stale = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY, corpus_version="v1")
    fresh = await manager.lookup(tenant_id=TENANT_A, query=REFUND_500, corpus_version="v2")
    assert stale.hit is None
    assert fresh.hit is not None


async def test_invalidate_whole_tenant_leaves_other_tenants_alone(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY, tenant=TENANT_A)
    await store_answer(manager, RESET_QUERY, tenant=TENANT_B)

    removed = await manager.invalidate(TENANT_A)

    assert removed == 1
    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).hit is None
    assert (await manager.lookup(tenant_id=TENANT_B, query=RESET_QUERY)).hit is not None


async def test_bumping_the_corpus_version_misses_without_invalidation(
    settings: Settings,
) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY, corpus_version="v1")

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY, corpus_version="v2")

    assert lookup.hit is None


async def test_entry_expires_in_the_backend(settings: Settings) -> None:
    clock = FakeClock()
    backend = InMemoryBackend(clock=clock)
    tuned = tune(settings, local_enabled=False, semantic_ttl_s=60)
    manager = make_manager(tuned, backend=backend)
    await store_answer(manager, RESET_QUERY)

    clock.advance(61)

    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).hit is None


# ------------------------------------------------------- graceful degradation
async def test_backend_outage_returns_a_miss_not_an_error(settings: Settings) -> None:
    manager = make_manager(settings, backend=ExplodingBackend())

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.hit is None
    assert lookup.tier is CacheTier.MISS
    assert manager.counters.degraded_calls >= 2  # exact + semantic


async def test_backend_outage_still_writes_the_local_tier(settings: Settings) -> None:
    manager = make_manager(settings, backend=ExplodingBackend())

    result = await store_answer(manager, RESET_QUERY)

    assert result.stored
    assert result.tiers == (CacheTier.LOCAL,)
    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).tier is CacheTier.LOCAL


async def test_backend_outage_with_no_local_tier_reports_nothing_stored(
    settings: Settings,
) -> None:
    tuned = tune(settings, local_enabled=False)
    manager = make_manager(tuned, backend=ExplodingBackend())

    result = await store_answer(manager, RESET_QUERY)

    assert not result.stored
    assert result.reason == "all cache tiers unavailable"


async def test_outage_during_invalidation_is_survivable(settings: Settings) -> None:
    manager = make_manager(settings, backend=ExplodingBackend())

    removed = await manager.invalidate(TENANT_A)

    assert removed == 0
    assert manager.counters.degraded_calls == 1


async def test_stats_report_an_unavailable_backend(settings: Settings) -> None:
    manager = make_manager(settings, backend=ExplodingBackend())

    stats = await manager.stats(TENANT_A)

    assert stats["backend"]["available"] is False
    assert "counters" in stats
    assert "local" in stats


async def test_health_is_false_when_the_backend_is_down(settings: Settings) -> None:
    manager = make_manager(settings, backend=ExplodingBackend())

    assert await manager.health() is False


async def test_embedding_failure_degrades_to_a_miss(settings: Settings) -> None:
    embedder = FakeEmbedder()
    tuned = tune(settings, local_enabled=False, exact_enabled=False)
    manager = make_manager(tuned, backend=InMemoryBackend(), embedder=embedder)
    embedder.fail = True

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.hit is None
    assert manager.counters.degraded_calls == 1


# -------------------------------------------------------------- admission
async def test_short_query_is_not_stored(settings: Settings) -> None:
    manager = make_manager(settings)

    result = await store_answer(manager, "hi?")

    assert not result.stored
    assert result.reason is not None
    assert "min_query_chars" in result.reason
    assert manager.counters.store_refusals == 1


async def test_error_answer_is_not_stored(settings: Settings) -> None:
    manager = make_manager(settings)

    result = await store_answer(manager, RESET_QUERY, had_error=True)

    assert not result.stored
    assert manager.counters.stores == 0


async def test_volatile_question_is_stored_with_a_short_ttl(settings: Settings) -> None:
    manager = make_manager(settings)

    result = await store_answer(manager, "What is the latest release of the gateway?")

    assert result.stored
    assert result.ttl_s == DEFAULT_VOLATILE_TTL_S


async def test_stable_question_keeps_the_full_ttl(settings: Settings) -> None:
    manager = make_manager(settings)

    result = await store_answer(manager, RESET_QUERY)

    assert result.ttl_s == settings.cache.semantic_ttl_s


async def test_no_store_writes_nothing_anywhere(settings: Settings) -> None:
    backend = InMemoryBackend()
    manager = make_manager(settings, backend=backend)

    result = await store_answer(manager, RESET_QUERY, no_store=True)

    assert not result.stored
    assert result.reason == "no_store requested by caller"
    assert (await backend.stats())["entries"] == 0
    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).hit is None


# ------------------------------------------------------------------ switches
async def test_no_cache_bypasses_the_lookup_but_not_the_write(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY)

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY, no_cache=True)

    assert lookup.hit is None
    assert lookup.tiers_consulted == ()
    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).hit is not None


async def test_disabled_cache_neither_reads_nor_writes(settings: Settings) -> None:
    tuned = tune(settings, enabled=False)
    manager = make_manager(tuned)

    result = await store_answer(manager, RESET_QUERY)
    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert not result.stored
    assert result.reason == "cache disabled"
    assert lookup.hit is None
    assert lookup.tiers_consulted == ()


async def test_tiers_are_independently_switchable(settings: Settings) -> None:
    tuned = tune(settings, local_enabled=False, semantic_enabled=False)
    manager = make_manager(tuned)
    await store_answer(manager, RESET_QUERY)

    lookup = await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert lookup.tiers_consulted == (CacheTier.EXACT,)
    assert lookup.tier is CacheTier.EXACT


async def test_semantic_tier_off_means_no_vector_is_computed(settings: Settings) -> None:
    embedder = FakeEmbedder()
    tuned = tune(settings, semantic_enabled=False)
    manager = make_manager(tuned, embedder=embedder)

    await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    assert embedder.calls == 0


async def test_precomputed_embedding_is_reused(settings: Settings) -> None:
    embedder = FakeEmbedder({RESET_QUERY: BASE})
    manager = make_manager(settings, embedder=embedder)

    await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY, embedding=BASE)

    assert embedder.calls == 0


# --------------------------------------------------------------- bookkeeping
async def test_exact_hit_bumps_the_stored_hit_count(settings: Settings) -> None:
    backend = InMemoryBackend()
    writer = make_manager(settings, backend=backend)
    reader = make_manager(settings, backend=backend)
    await store_answer(writer, RESET_QUERY)
    key = writer.key_for(TENANT_A, RESET_QUERY)

    await reader.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    entry = await backend.get_exact(TENANT_A, key)
    assert entry is not None
    assert entry.hit_count == 1


async def test_counter_snapshot_has_the_dashboard_fields(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY)
    await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)

    snapshot = manager.counters.snapshot()

    assert snapshot["lookups"] == 1
    assert snapshot["hits"] == 1
    assert snapshot["hit_rate"] == 1.0
    for field in ("misses", "shadow_hits", "verification_rejects", "degraded_calls", "stores"):
        assert field in snapshot


async def test_stats_include_every_section(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY)

    stats = await manager.stats(TENANT_A)

    assert stats["enabled"] is True
    assert stats["backend"]["entries"] == 1
    assert stats["local"]["entries"] == 1
    assert stats["similarity_threshold"] == settings.cache.similarity_threshold


async def test_aclose_drops_the_local_tier(settings: Settings) -> None:
    manager = make_manager(settings)
    await store_answer(manager, RESET_QUERY)

    await manager.aclose()

    assert (await manager.lookup(tenant_id=TENANT_A, query=RESET_QUERY)).tier is not CacheTier.LOCAL


def test_fakes_satisfy_the_published_protocols() -> None:
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(InMemoryBackend(), CacheBackend)
    assert isinstance(ExplodingBackend(), CacheBackend)
