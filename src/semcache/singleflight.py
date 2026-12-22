"""Request coalescing.

When a popular question arrives 200 times in the second before its answer is cached,
a naive gateway makes 200 upstream calls and pays for 199 of them. This collapses
concurrent duplicates onto a single in-flight call.

It is a pure in-process mechanism: with N replicas you get at most N upstream calls
instead of one, which is still a large win and needs no coordination. Distributed
coalescing would need a Redis lock, and the added failure modes are not worth it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from semcache.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class FlightResult[T]:
    """What a caller got, and whether it paid for it."""

    value: T
    shared: bool
    """True if this caller joined someone else's in-flight call instead of making one.

    Every ``shared`` result is one upstream call (and its cost) that did not happen.
    """

    waiters: int = 1


class SingleFlight[T]:
    """Deduplicates concurrent calls that share a key."""

    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Task[T]] = {}
        self._waiters: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._coalesced = 0

    @property
    def coalesced_total(self) -> int:
        """Cumulative number of calls avoided. Reported as a metric."""
        return self._coalesced

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> FlightResult[T]:
        """Run ``fn`` once per key, sharing the result with concurrent callers.

        Exceptions propagate to every waiter: if the leader's call fails, nobody gets a
        silently wrong answer. Cancelling one waiter does not cancel the shared work,
        because the leader runs as its own task — otherwise the first client to hang up
        would fail everyone else waiting on it.
        """
        async with self._lock:
            task = self._inflight.get(key)
            if task is None:
                leader = True

                async def _run() -> T:
                    # create_task needs a coroutine; fn() is only Awaitable.
                    return await fn()

                task = asyncio.create_task(_run(), name=f"singleflight:{key[:48]}")
                self._inflight[key] = task
                self._waiters[key] = 1
            else:
                leader = False
                self._waiters[key] += 1
                self._coalesced += 1

        try:
            # shield() so a cancelled waiter cannot tear down work other callers need.
            value = await asyncio.shield(task)
        finally:
            async with self._lock:
                self._waiters[key] = self._waiters.get(key, 1) - 1
                if leader or self._waiters.get(key, 0) <= 0:
                    # The leader always clears the slot; a later arrival must start a
                    # fresh call rather than reuse a completed one.
                    if self._inflight.get(key) is task:
                        del self._inflight[key]
                    self._waiters.pop(key, None)

        waiters = 1 if leader else 2
        if not leader:
            log.debug("singleflight.shared", key_prefix=key[:16])
        return FlightResult(value=value, shared=not leader, waiters=waiters)

    async def aclose(self) -> None:
        """Cancel anything still in flight. Called on shutdown."""
        async with self._lock:
            tasks = list(self._inflight.values())
            self._inflight.clear()
            self._waiters.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
