"""Durable sinks for :class:`RequestRecord`.

The rule this module exists to enforce: **telemetry never fails or slows a request.**
Every path here either succeeds quietly or drops a record and counts the drop. The
worst outcome permitted is a gap in a chart.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

from semcache.config import TelemetrySettings
from semcache.logging import get_logger
from semcache.telemetry.base import RequestRecord

if TYPE_CHECKING:
    from semcache.telemetry.metrics import Metrics

_log = get_logger(__name__)

# Drops are logged on the first occurrence and then every N, so a sustained overload
# produces a usable signal instead of a log flood that costs more than the writes did.
_DROP_LOG_EVERY: Final = 100


@runtime_checkable
class RecordWriter(Protocol):
    """The slice of :class:`~semcache.storage.repositories.RequestRepository` the sink
    needs. Narrow on purpose: tests substitute a list-backed fake, and the sink never
    gains the ability to read or delete."""

    async def bulk_insert(self, records: Sequence[RequestRecord]) -> int: ...


def record_to_json(record: RequestRecord) -> dict[str, Any]:
    """Serializable form of a record, for the spill file.

    Built from ``dataclasses.fields`` rather than hand-listed, so a field added to
    :class:`RequestRecord` is spilled automatically instead of being silently lost in
    exactly the situation where the data is least replaceable.
    """
    payload: dict[str, Any] = {}
    for field_info in fields(record):
        value = getattr(record, field_info.name)
        payload[field_info.name] = value.isoformat() if hasattr(value, "isoformat") else value
    return payload


class NullSink:
    """Discards everything. Used in tests and whenever Postgres is disabled.

    Counts what it drops so a misconfigured deployment shows an empty dashboard *and*
    a non-zero counter, rather than an empty dashboard and no explanation.
    """

    name = "null"

    def __init__(self) -> None:
        self._received = 0

    @property
    def received(self) -> int:
        return self._received

    async def record(self, record: RequestRecord) -> None:
        self._received += 1

    async def flush(self) -> None:
        return None

    async def start(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class BatchingTelemetrySink:
    """Queues records in memory and writes them to Postgres in batches.

    The request path only ever calls :meth:`record`, which is a bounded-queue
    ``put_nowait`` — no awaiting, no I/O, no backpressure. A background task owns all
    database work, so a slow or dead Postgres shows up as queue depth and dropped
    records, never as latency on a user's answer.
    """

    name = "batching"

    def __init__(
        self,
        writer: RecordWriter,
        settings: TelemetrySettings,
        *,
        metrics: Metrics | None = None,
    ) -> None:
        self._writer = writer
        self._settings = settings
        self._metrics = metrics

        self._queue: asyncio.Queue[RequestRecord] = asyncio.Queue(
            maxsize=settings.sink_queue_maxsize
        )
        self._batch_size = settings.sink_batch_size
        self._flush_interval = settings.sink_flush_interval_s
        self._spill_path: Path | None = settings.sink_spill_path

        self._task: asyncio.Task[None] | None = None
        self._closed = False
        # Serialises writes between the drain task and an explicit flush(), so two
        # overlapping batches cannot interleave on the same connection.
        self._write_lock = asyncio.Lock()

        self._dropped = 0
        self._written = 0
        self._failed = 0
        self._spilled = 0
        self._batches = 0

    # ---------------------------------------------------------------- counters
    @property
    def dropped(self) -> int:
        """Records discarded without being written. Non-zero means data loss."""
        return self._dropped

    @property
    def written(self) -> int:
        return self._written

    @property
    def failed(self) -> int:
        """Records whose batch raised on write (they may have been spilled)."""
        return self._failed

    @property
    def spilled(self) -> int:
        return self._spilled

    @property
    def batches(self) -> int:
        return self._batches

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def stats(self) -> dict[str, int | bool]:
        """Snapshot for ``/healthz`` and for tests."""
        return {
            "queue_depth": self.queue_depth,
            "dropped": self._dropped,
            "written": self._written,
            "failed": self._failed,
            "spilled": self._spilled,
            "batches": self._batches,
            "running": self.is_running,
        }

    # --------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        """Spawn the drain task. Idempotent; safe to call from a lifespan handler."""
        if self.is_running:
            return
        self._closed = False
        self._task = asyncio.create_task(self._drain_forever(), name="semcache-telemetry-sink")
        _log.info(
            "telemetry.sink_started",
            batch_size=self._batch_size,
            flush_interval_s=self._flush_interval,
            queue_maxsize=self._queue.maxsize,
            spill_path=str(self._spill_path) if self._spill_path else None,
        )

    async def aclose(self) -> None:
        """Stop accepting, drain what is queued, then cancel the task.

        Flush *before* cancel on purpose: cancelling first could interrupt a write
        that is already in flight and lose that batch. Doing it in this order means
        the only records at risk are ones enqueued after ``_closed`` was set, and
        those are rejected anyway.
        """
        self._closed = True
        await self.flush()

        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        _log.info("telemetry.sink_closed", **self.stats())

    # ------------------------------------------------------------------- write
    async def record(self, record: RequestRecord) -> None:
        """Enqueue a record. Never blocks, never raises, never awaits I/O.

        On a full queue the *oldest* record is evicted to make room, matching the
        contract in :mod:`semcache.telemetry.base`: when the sink is behind, recent
        data is the data an operator is actually looking at.
        """
        if self._closed:
            self._count_drop("closed")
            return

        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            # Evict the head and retry once. Only once: a second failure means another
            # producer won the slot, and spinning here would be the backpressure this
            # whole class exists to avoid.
            with suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
                self._count_drop("queue_full")
            try:
                self._queue.put_nowait(record)
            except asyncio.QueueFull:
                self._count_drop("queue_full")

        if self._metrics is not None:
            self._metrics.set_queue_depth(self._queue.qsize())

    async def flush(self) -> None:
        """Drain everything currently queued and write it. Used by shutdown and tests.

        Runs the writes in the caller's task rather than signalling the drain task, so
        it works even when :meth:`start` was never called — which is how most tests
        and the one-shot CLI use this class.
        """
        while True:
            batch = self._take_nowait()
            if not batch:
                break
            await self._write_batch(batch)

        # Wait out any batch the drain task is writing right now, so a caller that
        # flushes and then reads the database sees everything.
        async with self._write_lock:
            pass

    # --------------------------------------------------------------- internals
    def _count_drop(self, reason: str) -> None:
        self._dropped += 1
        if self._metrics is not None:
            self._metrics.inc_dropped(reason)
        if self._dropped == 1 or self._dropped % _DROP_LOG_EVERY == 0:
            _log.warning(
                "telemetry.record_dropped",
                reason=reason,
                dropped_total=self._dropped,
                queue_depth=self._queue.qsize(),
            )

    def _take_nowait(self) -> list[RequestRecord]:
        """Pull up to one batch out of the queue without awaiting."""
        batch: list[RequestRecord] = []
        while len(batch) < self._batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _collect_batch(self) -> list[RequestRecord]:
        """Block for the first record, then gather more until full or until the flush
        interval expires. Low traffic pays at most ``sink_flush_interval_s`` of delay;
        high traffic fills a batch immediately and never waits."""
        batch = [await self._queue.get()]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._flush_interval

        while len(batch) < self._batch_size:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except TimeoutError:
                break
        return batch

    async def _drain_forever(self) -> None:
        """Background loop. Exits only by cancellation."""
        while True:
            batch = await self._collect_batch()
            await self._write_batch(batch)
            if self._metrics is not None:
                self._metrics.set_queue_depth(self._queue.qsize())

    async def _write_batch(self, batch: list[RequestRecord]) -> None:
        """Persist one batch. Swallows every failure by design.

        ``except Exception`` and not ``BaseException``: ``CancelledError`` must still
        propagate, or :meth:`aclose` could never stop the drain task.
        """
        if not batch:
            return

        async with self._write_lock:
            self._batches += 1
            try:
                inserted = await self._writer.bulk_insert(batch)
            except Exception as exc:
                self._failed += len(batch)
                if self._metrics is not None:
                    self._metrics.inc_batch("failed")
                _log.error(
                    "telemetry.batch_write_failed",
                    size=len(batch),
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                await self._spill(batch)
            else:
                self._written += len(batch)
                if self._metrics is not None:
                    self._metrics.inc_batch("ok")
                _log.debug("telemetry.batch_written", size=len(batch), inserted=inserted)

    async def _spill(self, batch: list[RequestRecord]) -> None:
        """Append a failed batch to the spill file as JSONL.

        Off the event loop via :func:`asyncio.to_thread`, because this runs precisely
        when the database is unhealthy and the request path is already under strain.
        Failure to spill is logged and then dropped: there is nowhere left to put it.
        """
        if self._spill_path is None:
            return
        try:
            lines = [json.dumps(record_to_json(r), separators=(",", ":")) for r in batch]
            await asyncio.to_thread(self._append_lines, self._spill_path, lines)
        except (OSError, TypeError, ValueError) as exc:
            _log.error(
                "telemetry.spill_failed",
                path=str(self._spill_path),
                size=len(batch),
                error=str(exc),
            )
            return
        self._spilled += len(batch)
        if self._metrics is not None:
            self._metrics.inc_batch("spilled")
        _log.warning("telemetry.batch_spilled", path=str(self._spill_path), size=len(batch))

    @staticmethod
    def _append_lines(path: Path, lines: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
