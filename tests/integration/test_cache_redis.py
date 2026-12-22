"""The Redis backend against a real Redis 8 with the Query Engine.

Run with::

    docker compose up -d redis
    pytest -m integration

Skipped — not failed — when Redis is unreachable or was started without the Query
Engine module, because a developer without Docker should still get a green suite.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator, Iterator

import pytest
from redis.exceptions import RedisError

from semcache.cache.base import CacheEntry
from semcache.cache.redis_backend import (
    RedisBackend,
    decode_vector,
    encode_vector,
    similarity_from_distance,
)
from semcache.config import RedisSettings
from semcache.errors import CacheUnavailableError
from semcache.types import ModelTier, TenantId, Usage, Vector

pytestmark = pytest.mark.integration

DIM = 8
TENANT_A = TenantId("t_itest_a")
TENANT_B = TenantId("t_itest_b")

# RediSearch only indexes database 0 ("Cannot create index on db != 0"), so isolation
# from whatever the developer keeps in their local cache comes from a dedicated key
# prefix and index name rather than a separate database.
REDIS_URL = os.environ.get("SEMCACHE_TEST_REDIS_URL", "redis://localhost:6379/0")
SETTINGS = RedisSettings(
    url=REDIS_URL,
    key_prefix="semcache_itest",
    index_name="idx:semcache_itest",
    socket_timeout_s=2.0,
    connect_timeout_s=2.0,
)


def vector_at(cosine: float) -> Vector:
    sine = (max(0.0, 1.0 - cosine * cosine)) ** 0.5
    return [cosine, sine, *([0.0] * (DIM - 2))]


BASE: Vector = vector_at(1.0)


def make_entry(
    key: str,
    *,
    tenant: TenantId = TENANT_A,
    query: str = "How do I reset my password?",
    answer: str = "Open Settings, then Security.",
    corpus: str = "v1",
    embedding: Vector | None = None,
) -> CacheEntry:
    return CacheEntry(
        key=key,
        tenant_id=tenant,
        query=query,
        normalized_query=query.lower().rstrip("?"),
        answer=answer,
        model="mock-small",
        tier=ModelTier.SMALL,
        usage=Usage(input_tokens=11, output_tokens=23),
        cost_usd=0.00042,
        corpus_version=corpus,
        embedding=embedding if embedding is not None else BASE,
        metadata={"source": "integration-test"},
    )


@pytest.fixture(scope="module", autouse=True)
def _drop_test_index() -> Iterator[None]:
    """Leave no trace on a shared dev Redis: drop the test index when the module ends.

    Synchronous and module-scoped on purpose: the async fixtures each run on their own
    per-function event loop, so this teardown opens one of its own.
    """
    yield

    async def drop() -> None:
        instance = RedisBackend(SETTINGS, dimensions=DIM)
        try:
            # redis-py leaves execute_command untyped; this is a raw admin command.
            await instance.client.execute_command(  # type: ignore[no-untyped-call]
                "FT.DROPINDEX", SETTINGS.index_name
            )
        finally:
            await instance.aclose()

    with contextlib.suppress(RedisError, OSError, CacheUnavailableError):
        asyncio.run(drop())


@pytest.fixture
async def backend() -> AsyncIterator[RedisBackend]:
    """A connected backend with a clean index, or a skip if Redis is not there."""
    instance = RedisBackend(SETTINGS, dimensions=DIM)
    if not await instance.health():
        await instance.aclose()
        pytest.skip(f"Redis is not reachable at {REDIS_URL}")
    try:
        await instance.ensure_index()
    except CacheUnavailableError as exc:
        await instance.aclose()
        pytest.skip(f"Redis cannot host the semantic cache index: {exc}")

    await _purge(instance)
    try:
        yield instance
    finally:
        await _purge(instance)
        await instance.aclose()


async def _purge(instance: RedisBackend) -> None:
    for tenant in (TENANT_A, TENANT_B):
        await instance.invalidate(tenant)


# ------------------------------------------------------------------ encoding
def test_vector_encoding_round_trips() -> None:
    vector = [0.5, -0.25, 0.125, 0.0, 1.0, -1.0, 0.75, 0.0625]

    assert decode_vector(encode_vector(vector)) == pytest.approx(vector)
    assert len(encode_vector(vector)) == len(vector) * 4


@pytest.mark.parametrize(
    ("distance", "expected"),
    [(0.0, 1.0), (0.05, 0.95), (1.0, 0.0), (1.5, 0.0), (-0.1, 1.0)],
)
def test_cosine_distance_becomes_clamped_similarity(distance: float, expected: float) -> None:
    assert similarity_from_distance(distance) == pytest.approx(expected)


# --------------------------------------------------------------------- index
async def test_ensure_index_is_idempotent(backend: RedisBackend) -> None:
    await backend.ensure_index()

    fresh = RedisBackend(SETTINGS, dimensions=DIM, client=backend.client)
    await fresh.ensure_index()  # a second worker booting must not crash


# ------------------------------------------------------------------- storage
async def test_put_and_get_exact_round_trip_every_field(backend: RedisBackend) -> None:
    entry = make_entry("k_round_trip")

    await backend.put(entry, ttl_s=60)
    found = await backend.get_exact(TENANT_A, "k_round_trip")

    assert found is not None
    assert found.key == entry.key
    assert found.tenant_id == entry.tenant_id
    assert found.query == entry.query
    assert found.answer == entry.answer
    assert found.model == entry.model
    assert found.tier is ModelTier.SMALL
    assert found.usage == entry.usage
    assert found.cost_usd == pytest.approx(entry.cost_usd)
    assert found.corpus_version == "v1"
    assert found.metadata == {"source": "integration-test"}
    assert found.embedding == pytest.approx(BASE)
    assert found.created_at.tzinfo is not None


async def test_missing_key_is_a_clean_miss(backend: RedisBackend) -> None:
    assert await backend.get_exact(TENANT_A, "never_written") is None


async def test_entries_carry_a_native_ttl(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_ttl"), ttl_s=42)

    ttl = await backend.client.ttl(f"{SETTINGS.key_prefix}:e:{TENANT_A}:k_ttl")

    assert 0 < int(ttl) <= 42


async def test_non_positive_ttl_writes_nothing(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_zero_ttl"), ttl_s=0)

    assert await backend.get_exact(TENANT_A, "k_zero_ttl") is None


async def test_touch_increments_without_extending_the_ttl(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_touch"), ttl_s=30)

    await backend.touch(TENANT_A, "k_touch")
    await backend.touch(TENANT_A, "k_touch")

    found = await backend.get_exact(TENANT_A, "k_touch")
    ttl = int(await backend.client.ttl(f"{SETTINGS.key_prefix}:e:{TENANT_A}:k_touch"))
    assert found is not None
    assert found.hit_count == 2
    assert ttl <= 30


# -------------------------------------------------------------------- search
async def test_knn_returns_the_nearest_entry_first(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_near", embedding=vector_at(0.98)), ttl_s=60)
    await backend.put(make_entry("k_far", embedding=vector_at(0.40)), ttl_s=60)

    results = await backend.search_semantic(TENANT_A, BASE, top_k=5, corpus_version="v1")

    assert [entry.key for entry, _ in results] == ["k_near", "k_far"]
    assert results[0][1] == pytest.approx(0.98, abs=1e-3)
    assert results[0][1] > results[1][1]


async def test_top_k_bounds_the_result_set(backend: RedisBackend) -> None:
    for index in range(5):
        await backend.put(
            make_entry(f"k_many_{index}", embedding=vector_at(0.9 - index * 0.05)), ttl_s=60
        )

    results = await backend.search_semantic(TENANT_A, BASE, top_k=2, corpus_version="v1")

    assert len(results) == 2


async def test_search_never_crosses_tenants(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_a", tenant=TENANT_A, embedding=BASE), ttl_s=60)
    await backend.put(make_entry("k_b", tenant=TENANT_B, embedding=BASE), ttl_s=60)

    results = await backend.search_semantic(TENANT_A, BASE, top_k=10, corpus_version="v1")

    assert [entry.key for entry, _ in results] == ["k_a"]
    assert all(entry.tenant_id == TENANT_A for entry, _ in results)


async def test_search_never_crosses_corpus_versions(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_v1", corpus="v1", embedding=BASE), ttl_s=60)
    await backend.put(make_entry("k_v2", corpus="v2", embedding=BASE), ttl_s=60)

    results = await backend.search_semantic(TENANT_A, BASE, top_k=10, corpus_version="v2")

    assert [entry.key for entry, _ in results] == ["k_v2"]


async def test_search_result_carries_the_full_payload(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_payload", answer="A full answer."), ttl_s=60)

    results = await backend.search_semantic(TENANT_A, BASE, top_k=1, corpus_version="v1")

    entry, similarity = results[0]
    assert entry.answer == "A full answer."
    assert entry.embedding == pytest.approx(BASE)
    assert 0.0 <= similarity <= 1.0


async def test_mismatched_embedding_width_is_rejected(backend: RedisBackend) -> None:
    with pytest.raises(CacheUnavailableError):
        await backend.search_semantic(TENANT_A, [0.1, 0.2], top_k=1, corpus_version="v1")


# -------------------------------------------------------------- invalidation
async def test_invalidate_by_key(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_one"), ttl_s=60)

    removed = await backend.invalidate(TENANT_A, key="k_one")

    assert removed == 1
    assert await backend.get_exact(TENANT_A, "k_one") is None


async def test_invalidate_by_corpus_version(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_old", corpus="v1"), ttl_s=60)
    await backend.put(make_entry("k_new", corpus="v2"), ttl_s=60)

    removed = await backend.invalidate(TENANT_A, corpus_version="v1")

    assert removed == 1
    assert await backend.get_exact(TENANT_A, "k_old") is None
    assert await backend.get_exact(TENANT_A, "k_new") is not None


async def test_invalidate_whole_tenant_spares_the_other(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_a1", tenant=TENANT_A), ttl_s=60)
    await backend.put(make_entry("k_a2", tenant=TENANT_A, corpus="v2"), ttl_s=60)
    await backend.put(make_entry("k_b1", tenant=TENANT_B), ttl_s=60)

    removed = await backend.invalidate(TENANT_A)

    assert removed == 2
    assert await backend.get_exact(TENANT_B, "k_b1") is not None


# --------------------------------------------------------------- operational
async def test_stats_count_entries(backend: RedisBackend) -> None:
    await backend.put(make_entry("k_s1"), ttl_s=60)
    await backend.put(make_entry("k_s2", tenant=TENANT_B), ttl_s=60)

    stats = await backend.stats(TENANT_A)

    assert stats["backend"] == "redis"
    assert stats["entries"] >= 2
    assert stats["tenant_entries"] == 1
    assert stats["used_memory_bytes"] > 0


async def test_health_is_true_when_connected(backend: RedisBackend) -> None:
    assert await backend.health() is True


async def test_unreachable_redis_raises_cache_unavailable() -> None:
    dead = RedisBackend(
        RedisSettings(
            url="redis://127.0.0.1:6399/0",
            socket_timeout_s=0.25,
            connect_timeout_s=0.25,
            index_name="idx:semcache_dead",
        ),
        dimensions=DIM,
    )
    try:
        assert await dead.health() is False
        with pytest.raises(CacheUnavailableError):
            await dead.get_exact(TENANT_A, "anything")
    finally:
        await dead.aclose()
