"""Sink behaviour under the conditions that actually happen in production:
a slow consumer, a dead database, and a shutdown mid-flight.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from semcache.config import TelemetrySettings
from semcache.telemetry.base import RequestRecord, TelemetrySink
from semcache.telemetry.metrics import Metrics
from semcache.telemetry.sink import BatchingTelemetrySink, NullSink, record_to_json
from semcache.types import CacheTier, ModelTier, RequestId, TenantId


class FakeWriter:
    """Stand-in for RequestRepository. Records what it was asked to write."""

    def __init__(self, *, fail: bool = False, delay_s: float = 0.0) -> None:
        self.batches: list[list[RequestRecord]] = []
        self.fail = fail
        self.delay_s = delay_s

    @property
    def written(self) -> list[RequestRecord]:
        return [r for batch in self.batches for r in batch]

    async def bulk_insert(self, records: Sequence[RequestRecord]) -> int:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("connection refused")
        self.batches.append(list(records))
        return len(records)


def make_record(index: int = 0) -> RequestRecord:
    return RequestRecord(
        request_id=RequestId(f"req_{index}"),
        tenant_id=TenantId("t_acme"),
        cache_tier=CacheTier.MISS,
        model="small-1",
        model_tier=ModelTier.SMALL,
        latency_ms=float(index),
    )


def make_settings(**overrides: object) -> TelemetrySettings:
    defaults: dict[str, object] = {
        "sink_batch_size": 10,
        "sink_flush_interval_s": 0.05,
        "sink_queue_maxsize": 100,
    }
    defaults.update(overrides)
    return TelemetrySettings(**defaults)  # type: ignore[arg-type]


async def wait_for(predicate: Callable[[], bool], limit_s: float = 2.0) -> None:
    """Poll until a background task has done its work, instead of sleeping blind."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not met before timeout")


# ------------------------------------------------------------------- protocol
def test_both_sinks_satisfy_the_protocol() -> None:
    assert isinstance(BatchingTelemetrySink(FakeWriter(), make_settings()), TelemetrySink)
    assert isinstance(NullSink(), TelemetrySink)


# -------------------------------------------------------------------- batching
async def test_flush_writes_everything_queued_in_one_batch() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(writer, make_settings())
    for i in range(5):
        await sink.record(make_record(i))

    assert writer.batches == []  # nothing written yet: record() does no I/O
    await sink.flush()

    assert len(writer.batches) == 1
    assert len(writer.batches[0]) == 5
    assert sink.written == 5


async def test_records_are_split_at_the_batch_size() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(writer, make_settings(sink_batch_size=2))
    for i in range(5):
        await sink.record(make_record(i))
    await sink.flush()

    assert [len(b) for b in writer.batches] == [2, 2, 1]
    assert [r.request_id for r in writer.written] == [f"req_{i}" for i in range(5)]


async def test_background_task_flushes_on_the_interval() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(writer, make_settings(sink_flush_interval_s=0.02))
    await sink.start()
    try:
        for i in range(3):
            await sink.record(make_record(i))
        # Fewer records than a batch: only the interval can trigger the write.
        await wait_for(lambda: len(writer.written) == 3)
        assert len(writer.batches) == 1
    finally:
        await sink.aclose()


async def test_a_full_batch_does_not_wait_for_the_interval() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(
        writer, make_settings(sink_batch_size=3, sink_flush_interval_s=30.0)
    )
    await sink.start()
    try:
        for i in range(3):
            await sink.record(make_record(i))
        await wait_for(lambda: len(writer.written) == 3, limit_s=1.0)
    finally:
        await sink.aclose()


# ---------------------------------------------------------------------- drops
async def test_a_full_queue_drops_the_oldest_and_counts_it() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(writer, make_settings(sink_queue_maxsize=2))
    for i in range(4):
        await sink.record(make_record(i))

    assert sink.dropped == 2
    assert sink.queue_depth == 2
    await sink.flush()
    # The newest survive: when the sink is behind, recent data is what is being
    # looked at.
    assert [r.request_id for r in writer.written] == ["req_2", "req_3"]


async def test_record_never_blocks_when_the_queue_is_full() -> None:
    sink = BatchingTelemetrySink(FakeWriter(), make_settings(sink_queue_maxsize=1))
    # If record() applied backpressure, this would hang rather than finish.
    await asyncio.wait_for(
        asyncio.gather(*(sink.record(make_record(i)) for i in range(200))), timeout=1.0
    )
    assert sink.dropped == 199
    assert sink.queue_depth == 1


async def test_drops_increment_the_prometheus_counter() -> None:
    metrics = Metrics()
    sink = BatchingTelemetrySink(FakeWriter(), make_settings(sink_queue_maxsize=1), metrics=metrics)
    await sink.record(make_record(0))
    await sink.record(make_record(1))
    assert (
        metrics.registry.get_sample_value(
            "semcache_telemetry_dropped_total", {"reason": "queue_full"}
        )
        == 1.0
    )


async def test_records_after_close_are_dropped_not_raised() -> None:
    sink = BatchingTelemetrySink(FakeWriter(), make_settings())
    await sink.aclose()
    await sink.record(make_record(0))
    assert sink.dropped == 1
    assert sink.queue_depth == 0


# ------------------------------------------------------------- database failure
async def test_a_write_failure_is_swallowed() -> None:
    writer = FakeWriter(fail=True)
    sink = BatchingTelemetrySink(writer, make_settings())
    await sink.record(make_record(0))

    await sink.flush()  # must not raise

    assert sink.failed == 1
    assert sink.written == 0


async def test_a_failed_batch_is_spilled_to_jsonl(tmp_path: Path) -> None:
    spill = tmp_path / "nested" / "spill.jsonl"
    writer = FakeWriter(fail=True)
    sink = BatchingTelemetrySink(writer, make_settings(sink_spill_path=spill))
    for i in range(3):
        await sink.record(make_record(i))
    await sink.flush()

    assert sink.spilled == 3
    lines = spill.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert first["request_id"] == "req_0"
    assert first["tenant_id"] == "t_acme"
    # Datetimes survive as ISO strings, so the file can be replayed later.
    assert first["occurred_at"].startswith("20")


async def test_failure_without_a_spill_path_still_does_not_raise() -> None:
    sink = BatchingTelemetrySink(FakeWriter(fail=True), make_settings(sink_spill_path=None))
    await sink.record(make_record(0))
    await sink.flush()
    assert sink.failed == 1
    assert sink.spilled == 0


async def test_a_failing_background_task_keeps_running() -> None:
    # A dead database must not kill the drain task: when Postgres comes back, the
    # sink has to still be there to use it.
    writer = FakeWriter(fail=True)
    sink = BatchingTelemetrySink(writer, make_settings(sink_flush_interval_s=0.01))
    await sink.start()
    try:
        await sink.record(make_record(0))
        await wait_for(lambda: sink.failed == 1)
        writer.fail = False
        await sink.record(make_record(1))
        await wait_for(lambda: sink.written == 1)
        assert sink.is_running
    finally:
        await sink.aclose()


def test_record_to_json_covers_every_field() -> None:
    payload = record_to_json(make_record(0))
    assert set(payload) >= {
        "request_id",
        "tenant_id",
        "occurred_at",
        "cache_tier",
        "model",
        "cost_usd",
        "baseline_cost_usd",
        "latency_ms",
        "status",
        "metadata",
    }
    json.dumps(payload)  # must be serialisable as-is


# ------------------------------------------------------------------- lifecycle
async def test_start_is_idempotent() -> None:
    sink = BatchingTelemetrySink(FakeWriter(), make_settings())
    await sink.start()
    await sink.start()
    try:
        drains = [t for t in asyncio.all_tasks() if t.get_name() == "semcache-telemetry-sink"]
        assert len(drains) == 1
        assert sink.is_running
    finally:
        await sink.aclose()


async def test_aclose_drains_then_stops_the_task() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(writer, make_settings(sink_flush_interval_s=30.0))
    await sink.start()
    for i in range(4):
        await sink.record(make_record(i))

    await sink.aclose()

    # Flushed on the way out rather than abandoned, even though the flush interval
    # had not expired.
    assert len(writer.written) == 4
    assert sink.is_running is False
    assert sink.queue_depth == 0


async def test_aclose_is_safe_without_start() -> None:
    sink = BatchingTelemetrySink(FakeWriter(), make_settings())
    await sink.record(make_record(0))
    await sink.aclose()
    await sink.aclose()


async def test_stats_reports_the_sink_state() -> None:
    writer = FakeWriter()
    sink = BatchingTelemetrySink(writer, make_settings())
    await sink.record(make_record(0))
    await sink.flush()
    stats = sink.stats()
    assert stats["written"] == 1
    assert stats["dropped"] == 0
    assert stats["batches"] == 1
    assert stats["running"] is False


# -------------------------------------------------------------------- NullSink
async def test_null_sink_counts_but_discards() -> None:
    sink = NullSink()
    await sink.start()
    for i in range(3):
        await sink.record(make_record(i))
    await sink.flush()
    await sink.aclose()
    assert sink.received == 3
    assert sink.name == "null"
