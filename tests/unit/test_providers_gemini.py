"""GeminiProvider against an injected fake client.

No network, no key, no SDK objects: the provider only touches
``client.aio.models.generate_content`` and ``client.aio.aclose``, so the double is a
handful of namespaces. Every SDK field the provider reads is reproduced here, which
makes this file the checklist to re-verify when the SDK is upgraded.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from semcache.config import ProviderSettings
from semcache.errors import (
    ConfigError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitedError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from semcache.providers.base import CompletionRequest, LLMProvider
from semcache.providers.gemini import GeminiProvider

PROMPT = "What is a semantic cache?"
REQUEST = CompletionRequest(prompt=PROMPT, model="gemini-2.5-flash")


class FakeModels:
    def __init__(self, outcome: object) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class FakeAio:
    def __init__(self, models: FakeModels) -> None:
        self.models = models
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class FakeClient:
    def __init__(self, outcome: object) -> None:
        self.aio = FakeAio(FakeModels(outcome))


class FakeAPIError(Exception):
    """Shaped like ``google.genai.errors.APIError``: ``.code`` plus ``.status``."""

    def __init__(self, code: int, status: str = "ERROR") -> None:
        super().__init__(f"{code} {status}")
        self.code = code
        self.status = status


def make_usage(
    prompt_tokens: int | None = 120,
    output_tokens: int | None = 40,
    thoughts: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        thoughts_token_count=thoughts,
    )


def make_candidate(
    text: str | None = "A semantic cache stores answers by query embedding.",
    finish_reason: object = SimpleNamespace(name="STOP"),
    avg_logprobs: float | None = None,
    thought_text: str | None = None,
) -> SimpleNamespace:
    parts: list[SimpleNamespace] = []
    if thought_text is not None:
        parts.append(SimpleNamespace(text=thought_text, thought=True))
    if text is not None:
        parts.append(SimpleNamespace(text=text, thought=False))
    return SimpleNamespace(
        content=SimpleNamespace(parts=parts),
        finish_reason=finish_reason,
        avg_logprobs=avg_logprobs,
    )


_UNSET = object()


def make_sdk_response(
    candidates: list[SimpleNamespace] | None = None,
    usage: Any = _UNSET,
    block_reason: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        candidates=[make_candidate()] if candidates is None else candidates,
        usage_metadata=make_usage() if usage is _UNSET else usage,
        prompt_feedback=SimpleNamespace(block_reason=block_reason),
        model_version="gemini-2.5-flash-001",
        response_id="resp-abc123",
        text=None,
    )


def make_provider(outcome: object, **overrides: Any) -> GeminiProvider:
    settings = ProviderSettings(backend="gemini", **overrides)
    return GeminiProvider(settings, client=FakeClient(outcome))


# ----------------------------------------------------------------- construction
def test_missing_api_key_is_a_startup_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        GeminiProvider(ProviderSettings(backend="gemini"))
    assert "api_key" in excinfo.value.message


def test_blank_api_key_is_rejected() -> None:
    with pytest.raises(ConfigError):
        GeminiProvider(ProviderSettings(backend="gemini", api_key=SecretStr("   ")))


def test_a_key_builds_a_real_sdk_client_without_touching_the_network() -> None:
    pytest.importorskip("google.genai")
    provider = GeminiProvider(
        ProviderSettings(backend="gemini", api_key=SecretStr("test-key-not-real"))
    )
    assert provider.name == "gemini"


def test_satisfies_the_provider_protocol() -> None:
    assert isinstance(make_provider(make_sdk_response()), LLMProvider)


# ------------------------------------------------------------------ happy path
async def test_reads_text_usage_and_metadata_from_the_response() -> None:
    provider = make_provider(make_sdk_response())

    response = await provider.complete(REQUEST)

    assert response.text == "A semantic cache stores answers by query embedding."
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 40
    assert response.provider == "gemini"
    assert response.model == "gemini-2.5-flash-001"
    assert response.finish_reason == "stop"
    assert response.raw["usage_estimated"] is False
    assert response.raw["response_id"] == "resp-abc123"


async def test_thinking_tokens_are_billed_as_output() -> None:
    provider = make_provider(make_sdk_response(usage=make_usage(thoughts=90)))

    response = await provider.complete(REQUEST)

    assert response.usage.output_tokens == 130, "thought tokens are charged at output rates"


async def test_thought_parts_are_excluded_from_the_answer() -> None:
    provider = make_provider(
        make_sdk_response(candidates=[make_candidate(thought_text="let me think...")])
    )

    response = await provider.complete(REQUEST)

    assert "let me think" not in response.text


async def test_truncated_answers_report_a_length_finish_reason() -> None:
    provider = make_provider(
        make_sdk_response(
            candidates=[make_candidate(finish_reason=SimpleNamespace(name="MAX_TOKENS"))]
        )
    )

    response = await provider.complete(REQUEST)

    assert response.finish_reason == "max_tokens"
    assert response.is_truncated


async def test_a_plain_string_finish_reason_is_also_handled() -> None:
    provider = make_provider(make_sdk_response(candidates=[make_candidate(finish_reason="STOP")]))
    response = await provider.complete(REQUEST)
    assert response.finish_reason == "stop"


async def test_missing_usage_metadata_falls_back_to_an_estimate_and_says_so() -> None:
    provider = make_provider(make_sdk_response(usage=None))

    response = await provider.complete(
        CompletionRequest(prompt=PROMPT, model="gemini-2.5-flash", context="x" * 400)
    )

    assert response.raw["usage_estimated"] is True
    assert response.usage.input_tokens == math.ceil((len(PROMPT) + 400) / 4)
    assert response.usage.output_tokens == math.ceil(len(response.text) / 4)


async def test_partial_usage_metadata_is_treated_as_missing() -> None:
    provider = make_provider(make_sdk_response(usage=make_usage(output_tokens=None)))
    response = await provider.complete(REQUEST)
    assert response.raw["usage_estimated"] is True


# ------------------------------------------------------------------ confidence
async def test_confidence_is_derived_from_average_logprobs() -> None:
    provider = make_provider(
        make_sdk_response(candidates=[make_candidate(avg_logprobs=-0.1053605)])
    )

    response = await provider.complete(REQUEST)

    assert response.confidence == pytest.approx(0.9, abs=1e-3)


@pytest.mark.parametrize("avg", [None, 1.5, float("nan")], ids=["absent", "positive", "nan"])
async def test_confidence_is_none_when_logprobs_are_unusable(avg: float | None) -> None:
    """``None`` means "no signal"; a made-up number would silently steer routing."""
    provider = make_provider(make_sdk_response(candidates=[make_candidate(avg_logprobs=avg)]))
    response = await provider.complete(REQUEST)
    assert response.confidence is None


# ------------------------------------------------------------- request shaping
async def test_system_context_and_generation_knobs_are_passed_through() -> None:
    provider = make_provider(make_sdk_response(), timeout_s=12.0)
    request = CompletionRequest(
        prompt=PROMPT,
        model="gemini-2.5-flash",
        system="You are terse.",
        context="Redis vector sets hold the embeddings.",
        max_output_tokens=256,
        temperature=0.7,
        stop=("END",),
    )

    await provider.complete(request)

    call = provider._client.aio.models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    assert "Redis vector sets hold the embeddings." in call["contents"]
    assert PROMPT in call["contents"]
    assert call["config"]["system_instruction"] == "You are terse."
    assert call["config"]["max_output_tokens"] == 256
    assert call["config"]["temperature"] == 0.7
    assert call["config"]["stop_sequences"] == ["END"]
    # HttpOptions.timeout is milliseconds.
    assert call["config"]["http_options"]["timeout"] == 12_000


async def test_a_context_free_prompt_is_sent_verbatim() -> None:
    provider = make_provider(make_sdk_response())
    await provider.complete(REQUEST)
    assert provider._client.aio.models.calls[0]["contents"] == PROMPT


async def test_the_request_timeout_overrides_the_configured_default() -> None:
    provider = make_provider(make_sdk_response(), timeout_s=20.0)
    await provider.complete(
        CompletionRequest(prompt=PROMPT, model="gemini-2.5-flash", timeout_s=1.5)
    )
    assert provider._client.aio.models.calls[0]["config"]["http_options"]["timeout"] == 1_500


# --------------------------------------------------------------- bad responses
async def test_no_candidates_becomes_a_response_error_carrying_the_block_reason() -> None:
    provider = make_provider(make_sdk_response(candidates=[], block_reason="SAFETY"))

    with pytest.raises(ProviderResponseError) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value.details["block_reason"] == "SAFETY"
    assert excinfo.value.retryable is False


@pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "PROHIBITED_CONTENT"])
async def test_blocked_finish_reasons_become_response_errors(reason: str) -> None:
    provider = make_provider(
        make_sdk_response(candidates=[make_candidate(finish_reason=SimpleNamespace(name=reason))])
    )

    with pytest.raises(ProviderResponseError):
        await provider.complete(REQUEST)


async def test_an_empty_completion_is_an_error_not_an_empty_answer() -> None:
    provider = make_provider(make_sdk_response(candidates=[make_candidate(text="   ")]))

    with pytest.raises(ProviderResponseError):
        await provider.complete(REQUEST)


# --------------------------------------------------------------- error mapping
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (429, ProviderRateLimitedError),
        (408, ProviderTimeoutError),
        (504, ProviderTimeoutError),
        (500, ProviderError),
        (503, ProviderError),
        (400, ProviderResponseError),
        (404, ProviderResponseError),
    ],
)
async def test_http_status_codes_map_onto_our_exceptions(
    code: int, expected: type[ProviderError]
) -> None:
    provider = make_provider(FakeAPIError(code))

    with pytest.raises(expected) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value.details["status_code"] == code
    assert type(excinfo.value) is expected


async def test_retryability_matches_the_failure_kind() -> None:
    with pytest.raises(ProviderError) as server:
        await make_provider(FakeAPIError(503)).complete(REQUEST)
    assert server.value.retryable is True

    with pytest.raises(ProviderAuthError) as auth:
        await make_provider(FakeAPIError(401)).complete(REQUEST)
    assert auth.value.retryable is False


async def test_an_httpx_shaped_error_is_mapped_from_its_response() -> None:
    exc = Exception("boom")
    exc.response = SimpleNamespace(status_code=429)  # type: ignore[attr-defined]
    provider = make_provider(exc)

    with pytest.raises(ProviderRateLimitedError):
        await provider.complete(REQUEST)


@pytest.mark.parametrize(
    "exc",
    [TimeoutError("deadline"), type("ReadTimeout", (Exception,), {})("slow")],
    ids=["builtin", "sdk-named"],
)
async def test_transport_timeouts_map_to_provider_timeout(exc: BaseException) -> None:
    with pytest.raises(ProviderTimeoutError):
        await make_provider(exc).complete(REQUEST)


async def test_an_unrecognised_sdk_error_is_still_a_provider_error() -> None:
    provider = make_provider(RuntimeError("something new in the SDK"))

    with pytest.raises(ProviderError) as excinfo:
        await provider.complete(REQUEST)

    assert excinfo.value.details["error_type"] == "RuntimeError"
    assert excinfo.value.retryable is True


async def test_errors_never_leak_the_prompt() -> None:
    """A 400 from the API can echo the request body; our error must not carry it."""
    secret_prompt = "patient 12345 has condition X"
    provider = make_provider(FakeAPIError(400, status="INVALID_ARGUMENT"))

    with pytest.raises(ProviderResponseError) as excinfo:
        await provider.complete(CompletionRequest(prompt=secret_prompt, model="gemini-2.5-flash"))

    rendered = f"{excinfo.value.message} {excinfo.value.details}"
    assert secret_prompt not in rendered
    assert excinfo.value.details["upstream_status"] == "INVALID_ARGUMENT"


# ---------------------------------------------------------------- housekeeping
async def test_health_does_not_spend_a_token() -> None:
    provider = make_provider(make_sdk_response())
    assert await provider.health() is True
    assert provider._client.aio.models.calls == []


async def test_close_releases_the_sdk_pool() -> None:
    provider = make_provider(make_sdk_response())
    await provider.aclose()
    assert provider._client.aio.closed is True


async def test_close_tolerates_a_client_without_async_close() -> None:
    closed: list[bool] = []
    client = SimpleNamespace(close=lambda: closed.append(True))
    provider = GeminiProvider(ProviderSettings(backend="gemini"), client=client)
    await provider.aclose()
    assert closed == [True]
