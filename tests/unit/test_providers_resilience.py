"""ResilientProvider: deadlines, bounded retries and the circuit breaker.

Time is injected rather than slept through: a 30-second reset window is exercised in
microseconds, and the retry tests assert on the backoff values that *would* have been
slept instead of waiting for them.
"""

from __future__ import annotations

import asyncio

import pytest

from semcache.config import (
    AppSettings,
    Environment,
    PostgresSettings,
    ProviderSettings,
    RedisSettings,
    Settings,
)
from semcache.errors import (
    CircuitOpenError,
    ConfigError,
    ProviderAuthError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from semcache.providers.base import CompletionRequest, CompletionResponse, LLMProvider
from semcache.providers.factory import build_provider
from semcache.providers.mock import MockProvider
from semcache.providers.resilience import BreakerState, ResilientProvider
from semcache.types import Usage

REQUEST = CompletionRequest(prompt="What is a semantic cache?", model="mock-small")


def make_response(text: str = "ok") -> CompletionResponse:
    return CompletionResponse(
        text=text,
        model="mock-small",
        usage=Usage(input_tokens=1, output_tokens=1),
        provider="scripted",
        latency_ms=1.0,
    )


def make_settings(**overrides: float | int) -> ProviderSettings:
    base: dict[str, float | int] = {
        "max_retries": 0,
        "backoff_base_s": 0.25,
        "backoff_max_s": 4.0,
        "circuit_fail_threshold": 3,
        "circuit_reset_s": 30.0,
        "circuit_half_open_max_calls": 2,
        "timeout_s": 5.0,
    }
    base.update(overrides)
    return ProviderSettings(**base)  # type: ignore[arg-type]


class FakeClock:
    """Monotonic clock the test advances by hand."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RecordingSleep:
    """Stand-in for ``asyncio.sleep`` that records instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay_s: float) -> None:
        self.delays.append(delay_s)


class ScriptedProvider:
    """Replays a fixed sequence of outcomes; the last one repeats forever."""

    name: str = "scripted"

    def __init__(self, *outcomes: CompletionResponse | BaseException) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0
        self.closed = False
        self.healthy = True
        self.cancelled = False

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls += 1
        outcome = self._outcomes[min(self.calls - 1, len(self._outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def health(self) -> bool:
        return self.healthy

    async def aclose(self) -> None:
        self.closed = True


class HangingProvider:
    """Never returns, and records whether the timeout actually cancelled it."""

    name: str = "hanging"

    def __init__(self) -> None:
        self.cancelled = False

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return make_response()

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class GatedProvider:
    """Fails a fixed number of times, then blocks until the test opens the gate."""

    name: str = "gated"

    def __init__(self, fail_times: int) -> None:
        self.remaining_failures = fail_times
        self.started = 0
        self.gate = asyncio.Event()

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.started += 1
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise ProviderError("gated failure")
        await self.gate.wait()
        return make_response()

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


def wrap(
    inner: LLMProvider,
    settings: ProviderSettings | None = None,
    *,
    clock: FakeClock | None = None,
    sleep: RecordingSleep | None = None,
    jitter: float = 1.0,
) -> ResilientProvider:
    return ResilientProvider(
        inner,
        settings or make_settings(),
        sleep=sleep or RecordingSleep(),
        clock=clock or FakeClock(),
        jitter=lambda: jitter,
    )


async def test_satisfies_the_provider_protocol() -> None:
    assert isinstance(wrap(ScriptedProvider(make_response())), LLMProvider)


async def test_passes_through_a_successful_call_and_keeps_the_backend_name() -> None:
    inner = ScriptedProvider(make_response("answer"))
    provider = wrap(inner)

    response = await provider.complete(REQUEST)

    assert response.text == "answer"
    assert provider.name == "scripted"
    assert inner.calls == 1
    assert provider.breaker_state().state is BreakerState.CLOSED


# ------------------------------------------------------------------- timeouts
async def test_a_hung_call_becomes_a_provider_timeout() -> None:
    inner = HangingProvider()
    provider = wrap(inner, make_settings(max_retries=0))

    with pytest.raises(ProviderTimeoutError) as excinfo:
        await provider.complete(
            CompletionRequest(prompt="hello", model="mock-small", timeout_s=0.01)
        )

    assert excinfo.value.details["timeout_s"] == 0.01
    assert inner.cancelled, "the inner call must be cancelled, not left running"


async def test_the_configured_timeout_is_used_when_the_request_omits_one() -> None:
    provider = wrap(HangingProvider(), make_settings(timeout_s=0.01, max_retries=0))

    with pytest.raises(ProviderTimeoutError) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value.details["timeout_s"] == 0.01


async def test_a_timeout_counts_as_a_breaker_failure() -> None:
    provider = wrap(HangingProvider(), make_settings(timeout_s=0.01, circuit_fail_threshold=1))

    with pytest.raises(ProviderTimeoutError):
        await provider.complete(REQUEST)

    assert provider.breaker_state().state is BreakerState.OPEN


# -------------------------------------------------------------------- retries
async def test_retries_a_retryable_failure_then_succeeds() -> None:
    inner = ScriptedProvider(
        ProviderError("flaky"), ProviderError("flaky"), make_response("recovered")
    )
    sleep = RecordingSleep()
    provider = wrap(inner, make_settings(max_retries=2), sleep=sleep)

    response = await provider.complete(REQUEST)

    assert response.text == "recovered"
    assert inner.calls == 3
    assert len(sleep.delays) == 2


async def test_backoff_is_exponential_and_capped() -> None:
    inner = ScriptedProvider(ProviderError("flaky"))
    sleep = RecordingSleep()
    settings = make_settings(max_retries=3, backoff_base_s=0.5, backoff_max_s=1.5)
    # jitter() == 1.0 pins the sample to the top of the full-jitter window.
    provider = wrap(inner, settings, sleep=sleep, jitter=1.0)

    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)

    assert sleep.delays == [0.5, 1.0, 1.5]


async def test_full_jitter_can_collapse_the_whole_delay() -> None:
    inner = ScriptedProvider(ProviderError("flaky"))
    sleep = RecordingSleep()
    provider = wrap(inner, make_settings(max_retries=2), sleep=sleep, jitter=0.0)

    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)

    assert sleep.delays == [0.0, 0.0], "full jitter must span [0, cap], not [cap/2, cap]"


async def test_retries_are_bounded_and_the_last_error_surfaces() -> None:
    final = ProviderError("still broken", attempt="last")
    inner = ScriptedProvider(final)
    provider = wrap(inner, make_settings(max_retries=2))

    with pytest.raises(ProviderError) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value is final
    assert inner.calls == 3


@pytest.mark.parametrize(
    "error",
    [ProviderAuthError("bad key"), ProviderResponseError("blocked")],
    ids=["auth", "response"],
)
async def test_non_retryable_errors_are_raised_on_the_first_attempt(error: ProviderError) -> None:
    inner = ScriptedProvider(error)
    sleep = RecordingSleep()
    provider = wrap(inner, make_settings(max_retries=5), sleep=sleep)

    with pytest.raises(ProviderError) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value is error
    assert inner.calls == 1
    assert sleep.delays == []


async def test_an_unexpected_exception_is_translated_and_not_retried() -> None:
    inner = ScriptedProvider(ValueError("adapter bug"))
    sleep = RecordingSleep()
    provider = wrap(inner, make_settings(max_retries=3), sleep=sleep)

    with pytest.raises(ProviderError) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value.code == "provider_error"
    assert excinfo.value.details["error_type"] == "ValueError"
    assert excinfo.value.retryable is False
    assert inner.calls == 1
    assert sleep.delays == []


# ------------------------------------------------------------- circuit breaker
async def test_breaker_opens_after_consecutive_failures_and_sheds_load() -> None:
    inner = ScriptedProvider(ProviderError("down"))
    provider = wrap(inner, make_settings(circuit_fail_threshold=3))

    for _ in range(3):
        with pytest.raises(ProviderError):
            await provider.complete(REQUEST)

    assert provider.breaker_state().state is BreakerState.OPEN

    with pytest.raises(CircuitOpenError) as excinfo:
        await provider.complete(REQUEST)

    assert inner.calls == 3, "an open breaker must not reach the upstream"
    assert excinfo.value.details["retry_after_s"] > 0


async def test_a_success_resets_the_consecutive_failure_count() -> None:
    inner = ScriptedProvider(
        ProviderError("blip"), ProviderError("blip"), make_response(), ProviderError("blip")
    )
    provider = wrap(inner, make_settings(circuit_fail_threshold=3))

    for _ in range(2):
        with pytest.raises(ProviderError):
            await provider.complete(REQUEST)
    await provider.complete(REQUEST)
    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)

    assert provider.breaker_state().state is BreakerState.CLOSED
    assert provider.breaker_state().consecutive_failures == 1


async def test_half_open_probe_success_closes_the_breaker() -> None:
    inner = ScriptedProvider(ProviderError("down"), ProviderError("down"), make_response("back up"))
    clock = FakeClock()
    provider = wrap(inner, make_settings(circuit_fail_threshold=2), clock=clock)

    for _ in range(2):
        with pytest.raises(ProviderError):
            await provider.complete(REQUEST)
    assert provider.breaker_state().state is BreakerState.OPEN

    clock.advance(30.0)
    response = await provider.complete(REQUEST)

    assert response.text == "back up"
    assert provider.breaker_state().state is BreakerState.CLOSED
    assert provider.breaker_state().consecutive_failures == 0


async def test_half_open_probe_failure_reopens_the_breaker() -> None:
    inner = ScriptedProvider(ProviderError("down"))
    clock = FakeClock()
    provider = wrap(inner, make_settings(circuit_fail_threshold=2), clock=clock)

    for _ in range(2):
        with pytest.raises(ProviderError):
            await provider.complete(REQUEST)

    clock.advance(30.0)
    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)  # the probe
    assert inner.calls == 3
    assert provider.breaker_state().state is BreakerState.OPEN

    # The reset window restarts from the failed probe, so we are shedding again.
    clock.advance(1.0)
    with pytest.raises(CircuitOpenError):
        await provider.complete(REQUEST)
    assert inner.calls == 3


async def test_half_open_admits_at_most_the_configured_probe_count_under_load() -> None:
    """A burst must not turn the recovery probe into a second stampede."""
    inner = GatedProvider(fail_times=2)
    clock = FakeClock()
    provider = wrap(
        inner,
        make_settings(circuit_fail_threshold=2, circuit_half_open_max_calls=2),
        clock=clock,
    )

    for _ in range(2):
        with pytest.raises(ProviderError):
            await provider.complete(REQUEST)
    assert provider.breaker_state().state is BreakerState.OPEN
    assert inner.started == 2

    clock.advance(30.0)
    tasks = [asyncio.create_task(provider.complete(REQUEST)) for _ in range(50)]
    await asyncio.sleep(0.05)  # let every task reach either the gate or a rejection

    rejected = [t for t in tasks if t.done()]
    assert len(rejected) == 48
    assert all(isinstance(t.exception(), CircuitOpenError) for t in rejected)
    assert inner.started == 4, "only two probes may reach a recovering upstream"

    inner.gate.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert sum(isinstance(r, CompletionResponse) for r in results) == 2
    assert provider.breaker_state().state is BreakerState.CLOSED


async def test_circuit_open_is_not_retried_internally() -> None:
    inner = ScriptedProvider(ProviderError("down"))
    sleep = RecordingSleep()
    provider = wrap(inner, make_settings(circuit_fail_threshold=1, max_retries=3), sleep=sleep)

    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)
    sleep.delays.clear()

    with pytest.raises(CircuitOpenError):
        await provider.complete(REQUEST)

    assert sleep.delays == [], "shedding load must be immediate, not after a backoff"


async def test_breaker_snapshot_is_exposed_for_health_endpoints() -> None:
    inner = ScriptedProvider(ProviderError("down", code_hint="x"))
    provider = wrap(inner, make_settings(circuit_fail_threshold=1))

    assert provider.breaker_state().is_available is True

    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)

    snapshot = provider.breaker_state()
    assert snapshot.state is BreakerState.OPEN
    assert snapshot.is_available is False
    assert snapshot.last_error_code == "provider_error"
    assert snapshot.opened_for_s is not None


# ---------------------------------------------------------------- housekeeping
async def test_health_is_false_while_the_breaker_is_open() -> None:
    inner = ScriptedProvider(ProviderError("down"))
    provider = wrap(inner, make_settings(circuit_fail_threshold=1))

    assert await provider.health() is True
    with pytest.raises(ProviderError):
        await provider.complete(REQUEST)
    assert await provider.health() is False


async def test_health_delegates_to_the_backend_and_never_raises() -> None:
    inner = ScriptedProvider(make_response())
    provider = wrap(inner)
    inner.healthy = False
    assert await provider.health() is False


async def test_close_is_delegated() -> None:
    inner = ScriptedProvider(make_response())
    provider = wrap(inner)
    await provider.aclose()
    assert inner.closed


# --------------------------------------------------------------------- factory
def make_root_settings(backend: str) -> Settings:
    return Settings(
        app=AppSettings(env=Environment.TEST),
        redis=RedisSettings(enabled=False),
        postgres=PostgresSettings(enabled=False),
        provider=ProviderSettings(backend=backend),  # type: ignore[arg-type]
    )


def test_factory_wraps_the_mock_backend_in_the_resilience_envelope() -> None:
    provider = build_provider(make_root_settings("mock"))

    assert isinstance(provider, ResilientProvider)
    assert isinstance(provider.inner, MockProvider)
    assert provider.name == "mock"


def test_factory_rejects_an_unknown_backend() -> None:
    settings = make_root_settings("mock")
    object.__setattr__(settings.provider, "backend", "llamafile")

    with pytest.raises(ConfigError) as excinfo:
        build_provider(settings)

    assert excinfo.value.details["known"] == ["gemini", "mock"]
