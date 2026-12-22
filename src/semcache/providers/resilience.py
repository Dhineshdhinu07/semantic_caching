"""Timeouts, retries and a circuit breaker, as a provider decorator.

Wrapping rather than inheriting keeps the policy in one place: every backend gets the
same envelope, and a backend author cannot forget to implement it. ``ResilientProvider``
is itself an :class:`~semcache.providers.base.LLMProvider`, so nothing downstream knows
it is there.

Why a breaker at all: when an upstream is sick, retries make it sicker and every queued
request still pays the full timeout before failing. Shedding load fast is both cheaper
for us and kinder to them.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic

from semcache.config import ProviderSettings
from semcache.errors import CircuitOpenError, ProviderError, ProviderTimeoutError
from semcache.logging import get_logger
from semcache.providers.base import CompletionRequest, CompletionResponse, LLMProvider

_log = get_logger(__name__)

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]
JitterFn = Callable[[], float]


async def _default_sleep(delay_s: float) -> None:
    await asyncio.sleep(delay_s)


def _default_jitter() -> float:
    # Backoff jitter only has to decorrelate retries between callers; it is not a
    # security primitive, so the fast PRNG is the right tool.
    return random.random()  # noqa: S311


class BreakerState(StrEnum):
    """Circuit breaker states, in the usual three-state arrangement."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class BreakerSnapshot:
    """Point-in-time breaker reading, for ``/health`` and the dashboard."""

    state: BreakerState
    consecutive_failures: int
    half_open_in_flight: int
    opened_for_s: float | None = None
    last_error_code: str | None = None

    @property
    def is_available(self) -> bool:
        return self.state is not BreakerState.OPEN


class CircuitBreaker:
    """Consecutive-failure breaker with a bounded half-open probe window.

    All transitions happen under a single lock. Without it a burst of concurrent
    callers would each read ``OPEN``, each decide the reset window had elapsed, and
    stampede the recovering upstream with one "probe" per caller.
    """

    def __init__(
        self,
        *,
        fail_threshold: int,
        reset_s: float,
        half_open_max_calls: int,
        provider: str,
        clock: ClockFn = monotonic,
    ) -> None:
        self._fail_threshold = fail_threshold
        self._reset_s = reset_s
        self._half_open_max_calls = half_open_max_calls
        self._provider = provider
        self._clock = clock

        self._lock = asyncio.Lock()
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._half_open_in_flight = 0
        # Only meaningful while the state is OPEN; the state is the guard, so this
        # stays a plain float and no caller has to reason about None.
        self._opened_at = 0.0
        self._last_error_code: str | None = None

    async def acquire(self) -> None:
        """Reserve a slot, or raise :class:`CircuitOpenError` without calling upstream."""
        async with self._lock:
            if self._state is BreakerState.CLOSED:
                return

            if self._state is BreakerState.OPEN:
                elapsed = self._clock() - self._opened_at
                if elapsed < self._reset_s:
                    raise CircuitOpenError(
                        "upstream circuit is open",
                        provider=self._provider,
                        retry_after_s=round(self._reset_s - elapsed, 3),
                        last_error_code=self._last_error_code,
                    )
                self._transition(BreakerState.HALF_OPEN, reason="reset_elapsed")

            if self._half_open_in_flight >= self._half_open_max_calls:
                raise CircuitOpenError(
                    "upstream circuit is half-open and probe slots are taken",
                    provider=self._provider,
                    probe_limit=self._half_open_max_calls,
                )
            self._half_open_in_flight += 1

    async def on_success(self) -> None:
        """One successful probe closes the circuit; a success while closed clears failures."""
        async with self._lock:
            if self._state is BreakerState.OPEN:
                # A straggler that started before the breaker re-opened. It proves
                # nothing about the upstream's current health, so ignore it.
                return
            if self._state is BreakerState.HALF_OPEN:
                self._transition(BreakerState.CLOSED, reason="probe_succeeded")
            self._consecutive_failures = 0
            self._last_error_code = None

    async def on_failure(self, exc: ProviderError) -> None:
        """Count a failure; trip or re-trip the breaker when warranted."""
        async with self._lock:
            self._last_error_code = exc.code
            if self._state is BreakerState.HALF_OPEN:
                # One bad probe is enough: the upstream is still unhealthy.
                self._transition(BreakerState.OPEN, reason="probe_failed")
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._fail_threshold:
                self._transition(BreakerState.OPEN, reason="failure_threshold")

    def snapshot(self) -> BreakerSnapshot:
        """Cheap, lock-free read. May be a few microseconds stale; health checks do not care."""
        is_open = self._state is BreakerState.OPEN
        return BreakerSnapshot(
            state=self._state,
            consecutive_failures=self._consecutive_failures,
            half_open_in_flight=self._half_open_in_flight,
            opened_for_s=round(self._clock() - self._opened_at, 3) if is_open else None,
            last_error_code=self._last_error_code,
        )

    @property
    def state(self) -> BreakerState:
        return self._state

    def _transition(self, to_state: BreakerState, *, reason: str) -> None:
        """Move states and log it. Caller must hold the lock."""
        from_state = self._state
        if from_state is to_state:
            return
        self._state = to_state
        self._half_open_in_flight = 0
        if to_state is BreakerState.OPEN:
            self._opened_at = self._clock()
        elif to_state is BreakerState.CLOSED:
            self._consecutive_failures = 0

        # WARNING, not INFO: a breaker transition is the single most useful line in the
        # log when latency spikes. No prompt or response content is ever included.
        _log.warning(
            "circuit_breaker_transition",
            provider=self._provider,
            from_state=from_state.value,
            to_state=to_state.value,
            reason=reason,
            consecutive_failures=self._consecutive_failures,
            last_error_code=self._last_error_code,
        )


class ResilientProvider:
    """Wraps any provider with a timeout, bounded retries and a circuit breaker.

    ``sleep``, ``clock`` and ``jitter`` are injectable so tests can exercise minute-long
    recovery windows in microseconds without patching the event loop.
    """

    name: str

    def __init__(
        self,
        inner: LLMProvider,
        settings: ProviderSettings,
        *,
        sleep: SleepFn = _default_sleep,
        clock: ClockFn = monotonic,
        jitter: JitterFn = _default_jitter,
    ) -> None:
        self._inner = inner
        self._settings = settings
        self._sleep = sleep
        self._jitter = jitter
        # The wrapper is transparent: telemetry should record the backend's name.
        self.name = inner.name
        self._breaker = CircuitBreaker(
            fail_threshold=settings.circuit_fail_threshold,
            reset_s=settings.circuit_reset_s,
            half_open_max_calls=settings.circuit_half_open_max_calls,
            provider=inner.name,
            clock=clock,
        )

    @property
    def inner(self) -> LLMProvider:
        """The wrapped backend. Exposed for diagnostics, not for bypassing the envelope."""
        return self._inner

    def breaker_state(self) -> BreakerSnapshot:
        """Current breaker reading, for the health endpoint."""
        return self._breaker.snapshot()

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Run one completion under the full resilience envelope."""
        attempt = 0
        while True:
            # Checked every attempt: a retry must not slip past a breaker that just
            # tripped because of this very request.
            await self._breaker.acquire()
            try:
                response = await self._call_once(request)
            except ProviderError as exc:
                await self._breaker.on_failure(exc)
                if not exc.retryable or attempt >= self._settings.max_retries:
                    raise
                await self._backoff(attempt, exc, request)
                attempt += 1
                continue
            await self._breaker.on_success()
            return response

    async def health(self) -> bool:
        """False while the breaker is open, otherwise the backend's own verdict."""
        if self._breaker.state is BreakerState.OPEN:
            return False
        try:
            return await self._inner.health()
        except Exception:
            # base.py promises health() never raises; a backend that breaks that
            # promise must still not take the readiness probe down with it.
            _log.warning("provider_health_probe_failed", provider=self.name, exc_info=True)
            return False

    async def aclose(self) -> None:
        """Release the backend's resources."""
        await self._inner.aclose()

    # ------------------------------------------------------------------ internals
    async def _call_once(self, request: CompletionRequest) -> CompletionResponse:
        """One upstream attempt, under a hard deadline.

        The deadline is enforced here and not left to the SDK: an SDK that hangs below
        its own timeout would otherwise hold a server slot indefinitely.
        """
        timeout_s = request.timeout_s if request.timeout_s is not None else self._settings.timeout_s
        try:
            async with asyncio.timeout(timeout_s):
                return await self._inner.complete(request)
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                "upstream call exceeded its deadline",
                provider=self.name,
                model=request.model,
                timeout_s=timeout_s,
                request_id=request.request_id,
            ) from exc
        except ProviderError:
            raise
        except Exception as exc:
            # A raw SDK error must never reach the API layer: it would be rendered as
            # a 500 with a vendor stack trace instead of our typed 502.
            _log.error(
                "provider_unexpected_error",
                provider=self.name,
                model=request.model,
                error_type=type(exc).__name__,
                exc_info=True,
            )
            translated = ProviderError(
                "provider raised an unexpected error",
                provider=self.name,
                error_type=type(exc).__name__,
            )
            # An unexpected exception is a bug in the adapter, not a transient upstream
            # fault: retrying it just multiplies the same crash.
            translated.retryable = False
            raise translated from exc

    async def _backoff(self, attempt: int, exc: ProviderError, request: CompletionRequest) -> None:
        """Sleep for a full-jitter backoff interval.

        Full jitter (uniform over [0, cap]) rather than equal jitter: it is the variant
        that actually breaks up synchronised retry waves from many callers.
        """
        ceiling = min(self._settings.backoff_max_s, self._settings.backoff_base_s * (2**attempt))
        delay_s = ceiling * self._jitter()
        _log.warning(
            "provider_retry",
            provider=self.name,
            model=request.model,
            attempt=attempt + 1,
            max_retries=self._settings.max_retries,
            delay_ms=round(delay_s * 1000.0, 2),
            error_code=exc.code,
            request_id=request.request_id,
        )
        await self._sleep(delay_s)
