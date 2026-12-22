"""L0: the per-process LRU cache.

This tier exists to absorb the repeat traffic that arrives within a few seconds of
itself — retries, double-submits, a dashboard polling the same question — without
paying a network round-trip to Redis. It is deliberately small and short-lived: it is
a *coherence hazard* (every process holds its own copy and nothing invalidates a peer's),
so entries live for seconds, not hours, and the authoritative copy is always in Redis.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from semcache.cache.base import CacheEntry
from semcache.types import TenantId


@dataclass(slots=True)
class _Record:
    """An entry plus the monotonic deadline after which it must not be served."""

    entry: CacheEntry
    expires_at: float


class LocalLRUCache:
    """Bounded, TTL'd, O(1) LRU over :class:`CacheEntry` values.

    Not a :class:`~semcache.cache.base.CacheBackend`: it has no vector search and no
    cross-process visibility. It is a plain ``key -> CacheEntry`` store that the
    :class:`~semcache.cache.manager.CacheManager` consults before touching the network.

    Thread-safety: none. The gateway is single-threaded per event loop and every method
    here runs without an ``await``, so no other coroutine can interleave inside one.
    Adding a lock would cost more than it buys.
    """

    def __init__(
        self,
        *,
        max_entries: int,
        default_ttl_s: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """
        Args:
            max_entries: Hard ceiling on resident entries. The least-recently-used
                entry is evicted when it is exceeded.
            default_ttl_s: TTL applied when :meth:`put` is not given an explicit one.
            clock: Monotonic time source. Injectable so tests can advance time without
                sleeping. Monotonic (not wall-clock) so an NTP step cannot resurrect
                or prematurely expire entries.
        """
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if default_ttl_s <= 0:
            raise ValueError("default_ttl_s must be positive")

        self._max_entries = max_entries
        self._default_ttl_s = default_ttl_s
        self._clock = clock
        self._data: OrderedDict[str, _Record] = OrderedDict()

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    # ------------------------------------------------------------------ reads
    def get(self, key: str) -> CacheEntry | None:
        """Return a live entry and mark it most-recently-used, or ``None``.

        Expiry is checked lazily on read rather than by a sweeper task: an expired
        entry that is never read costs one dict slot until LRU pressure evicts it,
        which is cheaper than running a timer over the whole map.
        """
        record = self._data.get(key)
        if record is None:
            self.misses += 1
            return None

        if record.expires_at <= self._clock():
            del self._data[key]
            self.expirations += 1
            self.misses += 1
            return None

        self._data.move_to_end(key)
        self.hits += 1
        return record.entry

    def __contains__(self, key: str) -> bool:
        """Membership test that does *not* move the key or count as a hit."""
        record = self._data.get(key)
        return record is not None and record.expires_at > self._clock()

    def __len__(self) -> int:
        return len(self._data)

    # ----------------------------------------------------------------- writes
    def put(self, key: str, entry: CacheEntry, *, ttl_s: int | None = None) -> None:
        """Insert or refresh ``key``, evicting the LRU entry if the cache is full."""
        ttl = self._default_ttl_s if ttl_s is None else ttl_s
        if ttl <= 0:
            # A non-positive TTL means "do not keep this"; honour it instead of
            # storing something that is already stale.
            self._data.pop(key, None)
            return

        self._data[key] = _Record(entry=entry, expires_at=self._clock() + ttl)
        self._data.move_to_end(key)

        while len(self._data) > self._max_entries:
            self._data.popitem(last=False)
            self.evictions += 1

    # ------------------------------------------------------------ invalidation
    def invalidate(self, key: str) -> bool:
        """Drop one key. Returns whether it was present."""
        return self._data.pop(key, None) is not None

    def invalidate_tenant(self, tenant_id: TenantId) -> int:
        """Drop every entry belonging to one tenant. Returns how many were removed."""
        doomed = [k for k, r in self._data.items() if r.entry.tenant_id == tenant_id]
        for key in doomed:
            del self._data[key]
        return len(doomed)

    def invalidate_corpus(self, tenant_id: TenantId, corpus_version: str) -> int:
        """Drop one tenant's entries for a given corpus version (post-reindex)."""
        doomed = [
            k
            for k, r in self._data.items()
            if r.entry.tenant_id == tenant_id and r.entry.corpus_version == corpus_version
        ]
        for key in doomed:
            del self._data[key]
        return len(doomed)

    def clear(self) -> None:
        """Drop everything. Counters are preserved: they describe the process, not the map."""
        self._data.clear()

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        """Counters for the health/stats endpoint."""
        total = self.hits + self.misses
        return {
            "entries": len(self._data),
            "max_entries": self._max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "hit_rate": (self.hits / total) if total else 0.0,
        }


__all__ = ["LocalLRUCache"]
