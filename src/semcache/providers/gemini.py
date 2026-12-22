"""Google Gemini backend, built on the ``google-genai`` SDK.

The SDK is imported lazily inside the constructor so this module imports cleanly with
no API key, no network and (for a mock-only deployment) no SDK installed at all.

Everything that touches the SDK's object graph is read defensively with ``getattr``.
That is not paranoia about typos: response shapes change between SDK minor versions,
and a gateway that raises ``AttributeError`` on a field rename turns a cosmetic upstream
change into an outage. Unknown shapes degrade to an estimate and say so in ``raw``.
"""

from __future__ import annotations

import math
import time
from typing import Any

from semcache.config import ProviderSettings
from semcache.errors import (
    ConfigError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitedError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from semcache.logging import get_logger
from semcache.providers.base import CompletionRequest, CompletionResponse
from semcache.types import Usage

_log = get_logger(__name__)

_CHARS_PER_TOKEN = 4
"""Fallback ratio, used only when the API omits usage metadata."""

_BLOCKED_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
        "image_safety",
        "image_prohibited_content",
        "model_armor",
    }
)

_PROMPT_TEMPLATE = (
    "Answer the question using only the retrieved context below. If the context does "
    "not contain the answer, say so plainly instead of guessing.\n\n"
    "<context>\n{context}\n</context>\n\n"
    "Question: {question}"
)


def _estimate_tokens(chars: int) -> int:
    """Token estimate from a character count. Floor of 1 so empty text still bills."""
    return max(1, math.ceil(chars / _CHARS_PER_TOKEN))


def _as_int(value: object) -> int | None:
    """Coerce an SDK counter to ``int``, or ``None`` if it is absent or not a number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _finish_reason(candidate: object) -> str:
    """Normalise the SDK's finish reason to the lowercase strings ``base.py`` expects."""
    raw = getattr(candidate, "finish_reason", None)
    if raw is None:
        return "stop"
    name = getattr(raw, "name", None)
    text = name if isinstance(name, str) else str(raw)
    return text.rsplit(".", maxsplit=1)[-1].lower()


def _extract_text(candidate: object) -> str:
    """Join the candidate's text parts, skipping thinking parts.

    Preferred over ``response.text`` because that property warns (and in some versions
    raises) when a candidate carries no text, which is exactly the case we must turn
    into a typed error rather than a stack trace.
    """
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    chunks: list[str] = []
    for part in parts:
        if getattr(part, "thought", False):
            continue
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            chunks.append(text)
    return "".join(chunks)


def _block_reason(response: object) -> str | None:
    feedback = getattr(response, "prompt_feedback", None)
    raw = getattr(feedback, "block_reason", None)
    if raw is None:
        return None
    name = getattr(raw, "name", None)
    return name if isinstance(name, str) else str(raw)


def _status_code(exc: BaseException) -> int | None:
    """Best-effort HTTP status from an SDK exception.

    ``google.genai.errors.APIError`` exposes ``.code``; httpx-shaped errors expose
    ``.response.status_code``. Both are checked so the mapping survives the SDK
    swapping its transport.
    """
    for attr in ("code", "status_code"):
        if (value := _as_int(getattr(exc, attr, None))) is not None:
            return value
    return _as_int(getattr(getattr(exc, "response", None), "status_code", None))


class GeminiProvider:
    """Completion backend for Gemini models.

    Pass ``client`` to inject a double in tests; production builds one from
    ``settings.api_key``. Only ``client.aio.models.generate_content`` and
    ``client.aio.aclose`` are used, so the double stays small.
    """

    name: str = "gemini"

    def __init__(self, settings: ProviderSettings, *, client: Any | None = None) -> None:
        self._settings = settings
        if client is not None:
            self._client: Any = client
            return

        key = settings.api_key.get_secret_value() if settings.api_key is not None else ""
        if not key.strip():
            raise ConfigError(
                "provider.api_key is required when provider.backend is 'gemini'",
                hint="set SEMCACHE_PROVIDER__API_KEY, or run with backend='mock'",
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
            raise ConfigError(
                "the google-genai package is required for the gemini backend",
                error=str(exc),
            ) from exc
        self._client = genai.Client(api_key=key)

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Run one completion. Raises only ``semcache.errors`` provider exceptions."""
        started = time.perf_counter()
        try:
            response = await self._client.aio.models.generate_content(
                model=request.model,
                contents=self._render_contents(request),
                config=self._build_config(request),
            )
        except Exception as exc:
            raise self._translate(exc, request) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._to_response(response, request, latency_ms)

    async def health(self) -> bool:
        """Liveness without a billable call.

        A real generation would cost money on every scrape, so this only asserts that a
        client exists; upstream sickness is surfaced by the circuit breaker instead.
        """
        return self._client is not None

    async def aclose(self) -> None:
        """Close the SDK's HTTP pool, tolerating SDK versions that expose neither hook."""
        closer = getattr(getattr(self._client, "aio", None), "aclose", None)
        try:
            if callable(closer):
                await closer()
                return
            sync_close = getattr(self._client, "close", None)
            if callable(sync_close):
                sync_close()
        except Exception:
            # Shutdown is best-effort: a failed close must not mask the real reason
            # the process is stopping.
            _log.warning("provider_close_failed", provider=self.name, exc_info=True)

    # ------------------------------------------------------------------ internals
    def _render_contents(self, request: CompletionRequest) -> str:
        """Fold RAG context and the question into a single user turn."""
        if not request.context:
            return request.prompt
        return _PROMPT_TEMPLATE.format(context=request.context, question=request.prompt)

    def _build_config(self, request: CompletionRequest) -> dict[str, Any]:
        """Generation config as a plain dict.

        The SDK accepts ``GenerateContentConfigDict``, which keeps this module free of
        SDK imports and keeps the test double free of SDK types.
        """
        timeout_s = request.timeout_s if request.timeout_s is not None else self._settings.timeout_s
        config: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
            # HttpOptions.timeout is documented in milliseconds.
            "http_options": {"timeout": int(timeout_s * 1000)},
        }
        if request.system:
            config["system_instruction"] = request.system
        if request.stop:
            config["stop_sequences"] = list(request.stop)
        return config

    def _to_response(
        self, response: object, request: CompletionRequest, latency_ms: float
    ) -> CompletionResponse:
        candidates = list(getattr(response, "candidates", None) or [])
        if not candidates:
            raise ProviderResponseError(
                "gemini returned no candidates",
                model=request.model,
                block_reason=_block_reason(response),
                request_id=request.request_id,
            )

        candidate = candidates[0]
        finish_reason = _finish_reason(candidate)
        if finish_reason in _BLOCKED_FINISH_REASONS:
            raise ProviderResponseError(
                "gemini blocked the completion",
                model=request.model,
                finish_reason=finish_reason,
                block_reason=_block_reason(response),
                request_id=request.request_id,
            )

        text = _extract_text(candidate)
        if not text:
            fallback = getattr(response, "text", None)
            text = fallback if isinstance(fallback, str) else ""
        if not text.strip():
            raise ProviderResponseError(
                "gemini returned an empty completion",
                model=request.model,
                finish_reason=finish_reason,
                block_reason=_block_reason(response),
                request_id=request.request_id,
            )

        usage, estimated = self._usage(response, request, text)
        return CompletionResponse(
            text=text,
            model=str(getattr(response, "model_version", None) or request.model),
            usage=usage,
            provider=self.name,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            confidence=self._confidence(candidate),
            raw={
                "response_id": getattr(response, "response_id", None),
                "model_version": getattr(response, "model_version", None),
                "finish_reason": finish_reason,
                "block_reason": _block_reason(response),
                "usage_estimated": estimated,
                "avg_logprobs": getattr(candidate, "avg_logprobs", None),
            },
        )

    def _usage(self, response: object, request: CompletionRequest, text: str) -> tuple[Usage, bool]:
        """Real token counts when the API reports them, an estimate otherwise.

        The second element flags the estimate: a cost dashboard that cannot tell
        measured spend from a guess is worse than no dashboard.
        """
        meta = getattr(response, "usage_metadata", None)
        prompt_tokens = _as_int(getattr(meta, "prompt_token_count", None))
        output_tokens = _as_int(getattr(meta, "candidates_token_count", None))
        if prompt_tokens is None or output_tokens is None:
            _log.warning(
                "provider_usage_metadata_missing",
                provider=self.name,
                model=request.model,
                request_id=request.request_id,
            )
            prompt_chars = (
                len(request.prompt) + len(request.system or "") + len(request.context or "")
            )
            return (
                Usage(
                    input_tokens=_estimate_tokens(prompt_chars),
                    output_tokens=_estimate_tokens(len(text)),
                ),
                True,
            )

        # Thinking tokens are billed at the output rate, so they belong in output or
        # every reasoning-model request is under-costed.
        thoughts = _as_int(getattr(meta, "thoughts_token_count", None)) or 0
        return Usage(input_tokens=prompt_tokens, output_tokens=output_tokens + thoughts), False

    def _confidence(self, candidate: object) -> float | None:
        """Derive confidence from mean log-probability, or admit we do not know.

        ``exp(avg_logprobs)`` is the geometric-mean per-token probability: a real,
        bounded quantity. When the field is absent we return ``None`` rather than a
        plausible-looking constant, because the escalation policy treats ``None`` as
        "no signal" and a fabricated number would silently steer routing.
        """
        avg = getattr(candidate, "avg_logprobs", None)
        if isinstance(avg, bool) or not isinstance(avg, (int, float)):
            return None
        value = float(avg)
        if not math.isfinite(value) or value > 0:
            return None
        return round(min(1.0, math.exp(value)), 4)

    def _translate(self, exc: BaseException, request: CompletionRequest) -> ProviderError:
        """Map an SDK or transport failure onto our exception hierarchy.

        Error *messages* are deliberately built from the exception type and status only.
        An upstream 400 can echo the request body, and prompt text must never reach the
        logs or an API error payload.
        """
        if isinstance(exc, ProviderError):
            return exc

        details: dict[str, Any] = {
            "provider": self.name,
            "model": request.model,
            "error_type": type(exc).__name__,
            "request_id": request.request_id,
        }
        status = getattr(exc, "status", None)
        if isinstance(status, str):
            details["upstream_status"] = status

        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            return ProviderTimeoutError("gemini call timed out", **details)

        code = _status_code(exc)
        if code is not None:
            details["status_code"] = code
            if code in (401, 403):
                return ProviderAuthError("gemini rejected the credentials", **details)
            if code == 429:
                return ProviderRateLimitedError("gemini rate limit exceeded", **details)
            if code in (408, 504):
                return ProviderTimeoutError("gemini call timed out upstream", **details)
            if code >= 500:
                return ProviderError("gemini upstream error", **details)
            # Any other 4xx means the API rejected what we sent. Retrying replays the
            # same rejection, so this must not be marked retryable.
            return ProviderResponseError("gemini rejected the request", **details)

        return ProviderError("gemini call failed", **details)
