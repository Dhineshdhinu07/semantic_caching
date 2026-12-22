"""Request coalescing: the mechanism that stops a cache stampede costing real money."""

from __future__ import annotations

import asyncio

import pytest

from semcache.singleflight import SingleFlight


async def test_concurrent_duplicates_make_one_call() -> None:
    calls = 0

    async def work() -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return "answer"

    sf: SingleFlight[str] = SingleFlight()
    results = await asyncio.gather(*(sf.do("k", work) for _ in range(50)))

    assert calls == 1, "50 identical in-flight requests must make exactly one upstream call"
    assert all(r.value == "answer" for r in results)
    assert sum(1 for r in results if r.shared) == 49
    assert sf.coalesced_total == 49


async def test_different_keys_do_not_coalesce() -> None:
    calls = 0

    async def work() -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return calls

    sf: SingleFlight[int] = SingleFlight()
    await asyncio.gather(sf.do("a", work), sf.do("b", work), sf.do("c", work))
    assert calls == 3


async def test_slot_is_released_after_completion() -> None:
    calls = 0

    async def work() -> int:
        nonlocal calls
        calls += 1
        return calls

    sf: SingleFlight[int] = SingleFlight()
    first = await sf.do("k", work)
    second = await sf.do("k", work)

    # A later arrival must start a fresh call, not be handed a stale completed one.
    assert first.value == 1
    assert second.value == 2
    assert sf.inflight_count == 0


async def test_failure_propagates_to_every_waiter() -> None:
    async def boom() -> str:
        await asyncio.sleep(0.01)
        raise RuntimeError("upstream down")

    sf: SingleFlight[str] = SingleFlight()
    results = await asyncio.gather(*(sf.do("k", boom) for _ in range(5)), return_exceptions=True)
    assert len(results) == 5
    assert all(isinstance(r, RuntimeError) for r in results)
    # The failed slot must not be sticky.
    assert sf.inflight_count == 0


async def test_cancelled_waiter_does_not_kill_the_others() -> None:
    """The first client to hang up must not fail everyone waiting on the same call."""
    started = asyncio.Event()

    async def work() -> str:
        started.set()
        await asyncio.sleep(0.1)
        return "ok"

    sf: SingleFlight[str] = SingleFlight()
    leader = asyncio.create_task(sf.do("k", work))
    await started.wait()
    follower = asyncio.create_task(sf.do("k", work))
    await asyncio.sleep(0.01)

    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    assert (await follower).value == "ok"


async def test_aclose_cancels_inflight() -> None:
    async def forever() -> str:
        await asyncio.sleep(10)
        return "never"

    sf: SingleFlight[str] = SingleFlight()
    task = asyncio.create_task(sf.do("k", forever))
    await asyncio.sleep(0.01)
    await sf.aclose()
    assert sf.inflight_count == 0
    task.cancel()
