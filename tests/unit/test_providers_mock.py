"""MockProvider: determinism, accounting, and the confidence signal.

The mock is load-bearing -- the routing, cache and escalation suites all run against
it -- so these tests check the properties those suites depend on, not just that it
returns a string.
"""

from __future__ import annotations

import math
import time

import pytest

from semcache.config import ProviderSettings, RoutingSettings
from semcache.errors import ProviderError
from semcache.providers.base import CompletionRequest, LLMProvider
from semcache.providers.mock import (
    MockProvider,
    is_hard_prompt,
    model_tier_name,
    tier_latency_seconds,
)

FACTOID = "What is a semantic cache?"
REASONING = "Why does cosine similarity miss negation, and compare three fixes step by step?"


def make_provider(*, latency_ms: int = 0, failure_rate: float = 0.0) -> MockProvider:
    return MockProvider(
        ProviderSettings(mock_latency_ms=latency_ms, mock_failure_rate=failure_rate)
    )


def make_request(
    prompt: str = FACTOID,
    model: str = "mock-small",
    *,
    system: str | None = None,
    context: str | None = None,
    max_output_tokens: int = 1024,
) -> CompletionRequest:
    return CompletionRequest(
        prompt=prompt,
        model=model,
        system=system,
        context=context,
        max_output_tokens=max_output_tokens,
    )


async def test_satisfies_the_provider_protocol() -> None:
    assert isinstance(make_provider(), LLMProvider)


# ------------------------------------------------------------------- determinism
async def test_same_prompt_and_model_is_byte_identical_across_instances() -> None:
    first = await make_provider().complete(make_request())
    second = await make_provider().complete(make_request())

    assert first.text == second.text
    assert first.usage == second.usage
    assert first.confidence == second.confidence
    assert first.finish_reason == second.finish_reason


async def test_a_different_model_gives_a_different_answer() -> None:
    provider = make_provider()
    small = await provider.complete(make_request(model="mock-small"))
    large = await provider.complete(make_request(model="mock-large"))
    assert small.text != large.text


async def test_a_different_prompt_gives_a_different_answer() -> None:
    provider = make_provider()
    one = await provider.complete(make_request(prompt="What is a semantic cache?"))
    two = await provider.complete(make_request(prompt="What is a vector index?"))
    assert one.text != two.text


async def test_answer_quotes_the_question_rather_than_filler() -> None:
    response = await make_provider().complete(
        make_request(prompt="What is the cosine similarity threshold?")
    )
    assert "cosine similarity threshold" in response.text
    assert "lorem" not in response.text.lower()


async def test_context_is_acknowledged_only_when_supplied() -> None:
    provider = make_provider()
    grounded = await provider.complete(make_request(context="Redis stores query vectors."))
    ungrounded = await provider.complete(make_request())

    assert "retrieved context" in grounded.text
    assert "[ctx#" in grounded.text
    assert "[ctx#" not in ungrounded.text


async def test_stronger_tiers_produce_longer_answers() -> None:
    provider = make_provider()
    small = await provider.complete(make_request(model="mock-small"))
    large = await provider.complete(make_request(model="mock-large"))
    assert len(large.text) > len(small.text)


# ----------------------------------------------------------------------- usage
async def test_input_tokens_include_system_and_context() -> None:
    provider = make_provider()
    bare = await provider.complete(make_request())
    enriched = await provider.complete(make_request(system="You are terse.", context="A" * 400))

    assert enriched.usage.input_tokens > bare.usage.input_tokens
    # ~4 chars per token over prompt + system + context.
    expected = math.ceil((len(FACTOID) + len("You are terse.") + 400) / 4)
    assert enriched.usage.input_tokens == expected


async def test_output_tokens_track_the_generated_text() -> None:
    response = await make_provider().complete(make_request())
    assert response.usage.output_tokens == math.ceil(len(response.text) / 4)
    assert response.usage.total_tokens == (
        response.usage.input_tokens + response.usage.output_tokens
    )


async def test_answer_is_cut_at_the_output_budget() -> None:
    response = await make_provider().complete(
        make_request(model="mock-large", max_output_tokens=10)
    )
    assert response.finish_reason == "length"
    assert response.is_truncated
    assert response.usage.output_tokens <= 10


async def test_provider_and_raw_metadata_are_populated() -> None:
    response = await make_provider().complete(make_request(model="mock-large"))
    assert response.provider == "mock"
    assert response.model == "mock-large"
    assert response.raw["tier"] == "large"
    assert response.raw["mock"] is True


# --------------------------------------------------------------------- latency
def test_latency_multiplier_orders_the_tiers() -> None:
    small = tier_latency_seconds("mock-small", 100)
    medium = tier_latency_seconds("mock-medium", 100)
    large = tier_latency_seconds("mock-large", 100)
    assert small < medium < large
    assert small == pytest.approx(0.1)


def test_unknown_model_ids_fall_back_to_the_middle_tier() -> None:
    assert model_tier_name("gemini-2.5-flash-lite") == "medium"
    assert model_tier_name("mock-large") == "large"


async def test_configured_latency_is_actually_awaited() -> None:
    provider = MockProvider(ProviderSettings(mock_latency_ms=20))

    started = time.perf_counter()
    await provider.complete(make_request(model="mock-small"))
    small_s = time.perf_counter() - started

    started = time.perf_counter()
    await provider.complete(make_request(model="mock-large"))
    large_s = time.perf_counter() - started

    assert small_s >= 0.018
    assert large_s > small_s


# -------------------------------------------------------------- injected failures
async def test_zero_failure_rate_never_fails() -> None:
    provider = make_provider(failure_rate=0.0)
    for i in range(50):
        await provider.complete(make_request(prompt=f"question {i}"))


async def test_full_failure_rate_always_fails() -> None:
    provider = make_provider(failure_rate=1.0)
    with pytest.raises(ProviderError) as excinfo:
        await provider.complete(make_request())
    assert excinfo.value.retryable is True


async def test_failure_selection_is_reproducible_and_proportional() -> None:
    prompts = [f"question {i}" for i in range(200)]

    async def failures(provider: MockProvider) -> set[str]:
        failed: set[str] = set()
        for prompt in prompts:
            try:
                await provider.complete(make_request(prompt=prompt))
            except ProviderError:
                failed.add(prompt)
        return failed

    first = await failures(make_provider(failure_rate=0.5))
    second = await failures(make_provider(failure_rate=0.5))

    assert first == second, "the same prompts must fail on every run"
    assert 0.35 < len(first) / len(prompts) < 0.65


async def test_failure_injection_does_not_change_successful_answers() -> None:
    clean = await make_provider().complete(make_request())
    # A prompt that survives a 0.5 failure rate must still get the same answer.
    noisy_provider = make_provider(failure_rate=0.5)
    try:
        noisy = await noisy_provider.complete(make_request())
    except ProviderError:
        pytest.skip("this prompt happens to be in the failing bucket")
    assert noisy.text == clean.text


# ------------------------------------------------------------------ confidence
async def test_reasoning_prompts_report_low_confidence() -> None:
    response = await make_provider().complete(make_request(prompt=REASONING))
    assert response.confidence is not None
    assert 0.3 <= response.confidence <= 0.5


async def test_factoid_prompts_report_high_confidence() -> None:
    response = await make_provider().complete(make_request(prompt=FACTOID))
    assert response.confidence is not None
    assert 0.8 <= response.confidence <= 0.95


async def test_confidence_straddles_the_escalation_threshold() -> None:
    """The escalation policy is tuned against this band; keep it a real signal."""
    threshold = RoutingSettings().escalation_confidence_threshold
    provider = make_provider()

    hard = await provider.complete(make_request(prompt=REASONING))
    easy = await provider.complete(make_request(prompt=FACTOID))

    assert hard.confidence is not None and hard.confidence < threshold
    assert easy.confidence is not None and easy.confidence > threshold


def test_long_prompts_count_as_hard_even_without_markers() -> None:
    assert not is_hard_prompt("What is a cache?")
    assert is_hard_prompt("list the fields. " * 30)
    assert is_hard_prompt("Analyze the tradeoff")


# ----------------------------------------------------------------- housekeeping
async def test_health_and_close() -> None:
    provider = make_provider()
    assert await provider.health() is True
    await provider.aclose()
