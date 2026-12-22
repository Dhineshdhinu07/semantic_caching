"""An in-process :class:`~semcache.cache.base.CacheBackend` with brute-force search.

Its purpose is testability: every piece of cache logic — tier precedence, the
similarity threshold, the verification gate, shadow mode, invalidation — is exercised
against this backend with no Redis, no Docker and no network. It is also a usable
single-node dev backend.

It is *not* a production backend: search is O(n) over the tenant's entries and nothing
survives a restart. Scoping rules (tenant, corpus version, TTL) are implemented exactly
as the Redis backend implements them, so a test that passes here means something.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from semcache.cache.base import CacheEntry
from semcache.types import TenantId, Vector


@dataclass(slots=True)
class _Record:
    entry: CacheEntry
    expires_at: float


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Cosine similarity clamped to ``[0, 1]``.

    Negative cosines are clamped to 0 rather than kept: the similarity threshold is
    configured in ``[0, 1]`` and the Redis backend's ``1 - distance`` conversion is
    clamped the same way, so both backends score identically.
    """
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


class InMemoryBackend:
    """Dict-backed cache storage with linear-scan vector search."""

    name = "memory"

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        """
        Args:
            clock: Monotonic time source, injectable so tests can expire entries
                without sleeping.
        """
        self._clock = clock
        # Keyed by (tenant, key): the tenant is part of the key so that a bug in a
        # caller cannot make one tenant's key collide with another's.
        self._data: dict[tuple[TenantId, str], _Record] = {}

    # ------------------------------------------------------------------- reads
    async def get_exact(self, tenant_id: TenantId, key: str) -> CacheEntry | None:
        """L1 lookup by exact key."""
        record = self._data.get((tenant_id, key))
        if record is None:
            return None
        if record.expires_at <= self._clock():
            del self._data[(tenant_id, key)]
            return None
        return record.entry

    async def search_semantic(
        self,
        tenant_id: TenantId,
        embedding: Vector,
        *,
        top_k: int,
        corpus_version: str,
    ) -> list[tuple[CacheEntry, float]]:
        """Brute-force KNN, scoped to one tenant and one corpus version."""
        now = self._clock()
        scored: list[tuple[CacheEntry, float]] = []
        for (entry_tenant, _), record in self._data.items():
            if entry_tenant != tenant_id:
                continue
            if record.expires_at <= now:
                continue
            entry = record.entry
            if entry.corpus_version != corpus_version:
                continue
            if entry.embedding is None:
                continue
            scored.append((entry, cosine_similarity(embedding, entry.embedding)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------ writes
    async def put(self, entry: CacheEntry, *, ttl_s: int) -> None:
        """Store an entry for ``ttl_s`` seconds."""
        if ttl_s <= 0:
            self._data.pop((entry.tenant_id, entry.key), None)
            return
        self._data[(entry.tenant_id, entry.key)] = _Record(
            entry=entry, expires_at=self._clock() + ttl_s
        )

    async def touch(self, tenant_id: TenantId, key: str) -> None:
        """Bump the hit counter. Never raises: a stats update must not fail a request."""
        record = self._data.get((tenant_id, key))
        if record is None:
            return
        record.entry = dataclasses.replace(record.entry, hit_count=record.entry.hit_count + 1)

    async def invalidate(
        self, tenant_id: TenantId, *, key: str | None = None, corpus_version: str | None = None
    ) -> int:
        """Drop by key, by corpus version, or the tenant's whole namespace."""
        if key is not None:
            return 1 if self._data.pop((tenant_id, key), None) is not None else 0

        doomed = [
            map_key
            for map_key, record in self._data.items()
            if map_key[0] == tenant_id
            and (corpus_version is None or record.entry.corpus_version == corpus_version)
        ]
        for map_key in doomed:
            del self._data[map_key]
        return len(doomed)

    # ------------------------------------------------------------- operational
    async def stats(self, tenant_id: TenantId | None = None) -> dict[str, Any]:
        """Entry counts, optionally for a single tenant."""
        now = self._clock()
        live = [
            map_key
            for map_key, record in self._data.items()
            if record.expires_at > now and (tenant_id is None or map_key[0] == tenant_id)
        ]
        with_vectors = sum(1 for map_key in live if self._data[map_key].entry.embedding is not None)
        return {
            "backend": self.name,
            "entries": len(live),
            "vectors": with_vectors,
            "tenants": len({map_key[0] for map_key in live}),
        }

    async def health(self) -> bool:
        """Always healthy: there is nothing to be unreachable."""
        return True

    async def aclose(self) -> None:
        """No-op. Nothing is held open; data is dropped when the object is."""
        return


__all__ = ["InMemoryBackend", "cosine_similarity"]
