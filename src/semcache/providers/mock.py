"""Deterministic mock provider.

The entire unit suite and the keyless demo run against this, so it is deliberately not
a stub: it has to produce answers a dashboard can show, token counts a cost model can
multiply, and failures a retry test can reproduce. Every observable property is derived
from a SHA-256 of the request, so two runs on two machines agree byte for byte and a
flaky test can never be blamed on the fake.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import time

from semcache.config import ProviderSettings
from semcache.errors import ProviderError
from semcache.logging import get_logger
from semcache.providers.base import CompletionRequest, CompletionResponse
from semcache.types import Usage

_log = get_logger(__name__)

_CHARS_PER_TOKEN = 4
"""Rough English tokenizer ratio. Good enough for a fake; never used for real billing."""

_HARD_PROMPT_CHARS = 240
"""Above this length a prompt is treated as "needs thinking" regardless of wording."""

_REASONING_MARKERS: tuple[str, ...] = (
    "compare",
    "contrast",
    "why",
    "analyze",
    "analyse",
    "step by step",
    "step-by-step",
    "derive",
    "trade-off",
    "tradeoff",
    "pros and cons",
    "evaluate",
    "implication",
    "root cause",
    "walk me through",
    "reason about",
)

# Latency multipliers keyed by the model-id suffix. ModelSpec.avg_latency_ms is not
# reachable from here (the provider layer is deliberately registry-free), so the tier
# is read off the id. A large model must be visibly slower than a small one or the
# latency panel on the dashboard has nothing to show.
_TIER_LATENCY_MULTIPLIER: dict[str, float] = {"small": 1.0, "medium": 1.7, "large": 3.3}
_DEFAULT_TIER = "medium"

_QUESTION_PREFIXES: tuple[str, ...] = (
    "can you explain",
    "could you explain",
    "walk me through",
    "tell me about",
    "what are the",
    "what is the",
    "what are",
    "what is",
    "what's",
    "how do i",
    "how does",
    "how can i",
    "how do",
    "why does",
    "why is",
    "why do",
    "when should i",
    "where does",
    "who is",
    "explain",
    "describe",
    "compare",
    "summarize",
    "summarise",
)

_TRAILING_STOPWORDS: frozenset[str] = frozenset(
    {"and", "or", "but", "the", "a", "an", "of", "to", "in", "on", "for", "with", "that"}
)

_SAFE_TO_LOWERCASE: frozenset[str] = frozenset(
    {
        "who",
        "what",
        "when",
        "where",
        "how",
        "which",
        "the",
        "a",
        "an",
        "is",
        "are",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "my",
        "our",
        "your",
        "this",
        "these",
        "those",
        "it",
        "if",
        "in",
        "on",
        "for",
    }
)

_OPENERS: tuple[str, ...] = (
    "Based on the retrieved context, {subject} comes down to a few concrete points.",
    "The indexed documents cover {subject} directly, so here is the short version.",
    "Short answer on {subject}: the sources agree, with one caveat worth flagging.",
    "{Subject} is easiest to understand by working outward from what the sources state.",
)

_BODIES: tuple[str, ...] = (
    "The passages describe the normal path first and then the exceptions that apply "
    "once load, scale or cost enter the picture.",
    "Two of the retrieved chunks agree on the mechanism and a third adds the "
    "operational detail that usually gets missed in summaries.",
    "In practice the behaviour is governed by a small number of thresholds, and the "
    "defaults are chosen to fail safe rather than to be optimal.",
    "The important distinction is between what the system guarantees and what it "
    "merely does by default, because only the first survives a configuration change.",
    "Measured results in the sources point the same way, though the sample is small "
    "enough that the margin should be treated as indicative rather than settled.",
)

_CLOSERS: tuple[str, ...] = (
    "If you need the exact numbers, they are in the cited passages rather than here.",
    "Anything beyond this is not supported by the retrieved context.",
    "Worth re-checking against a fresher index if the answer has to be current.",
    "The rest of the detail is implementation-specific and varies by deployment.",
)


def _digest(prompt: str, model: str, *, domain: str = "answer") -> bytes:
    """Stable 32-byte seed for one (prompt, model) pair.

    ``domain`` separates independent decisions (answer text vs. failure injection) so
    that turning up ``mock_failure_rate`` does not also change every answer.
    """
    payload = f"{domain}\x1f{model}\x1f{prompt}".encode()
    return hashlib.sha256(payload).digest()


def _frac(digest: bytes, offset: int) -> float:
    """Deterministic float in [0, 1) read out of the digest at ``offset``."""
    window = digest[offset : offset + 8]
    return int.from_bytes(window, "big") / 2**64


def _pick(pool: tuple[str, ...], digest: bytes, offset: int) -> str:
    return pool[digest[offset] % len(pool)]


def model_tier_name(model: str) -> str:
    """Tier implied by a model id suffix (``mock-large`` -> ``large``).

    Unknown ids fall back to the middle tier rather than raising: an unrecognised
    model is a routing bug, and failing the completion would hide it behind a 502.
    """
    tail = model.rsplit("-", maxsplit=1)[-1].lower()
    return tail if tail in _TIER_LATENCY_MULTIPLIER else _DEFAULT_TIER


def tier_latency_seconds(model: str, base_ms: int) -> float:
    """Simulated round-trip for ``model``. Exposed so the demo can tune it."""
    return (base_ms * _TIER_LATENCY_MULTIPLIER[model_tier_name(model)]) / 1000.0


def _estimate_tokens(chars: int) -> int:
    """Token estimate from a character count. Floor of 1 so empty text still bills."""
    return max(1, math.ceil(chars / _CHARS_PER_TOKEN))


def _subject(prompt: str) -> str:
    """The question's topic, stripped of its interrogative opening.

    Answers have to read as if they are about the question that was asked; the demo
    dashboard shows them verbatim next to the query.
    """
    text = " ".join(prompt.split()).rstrip("?.! ")
    lowered = text.lower()
    for prefix in _QUESTION_PREFIXES:
        if lowered.startswith(prefix):
            text = text[len(prefix) :].lstrip(" ,:-")
            break
    words = text.split()
    if len(words) > 14:
        # Cutting mid-clause leaves a dangling "and"/"the" that reads like a bug in the
        # demo, so trim back to the last word that can end a phrase.
        words = words[:14]
        while words and words[-1].lower().strip(",;:") in _TRAILING_STOPWORDS:
            words.pop()
        text = " ".join(words).rstrip(",;:-")
    if words and words[0].lower() in _SAFE_TO_LOWERCASE:
        # The subject is spliced mid-sentence. Only de-capitalise words that are never
        # proper nouns: lowercasing blindly would turn "Redis" into "redis".
        text = text[:1].lower() + text[1:]
    return text or "this question"


def is_hard_prompt(prompt: str) -> bool:
    """Whether the prompt looks like it needs reasoning rather than lookup.

    This is the signal the escalation policy is tested against, so it has to track
    something real: multi-step wording, or sheer length.
    """
    lowered = prompt.lower()
    return len(prompt) > _HARD_PROMPT_CHARS or any(m in lowered for m in _REASONING_MARKERS)


class MockProvider:
    """Offline stand-in for a real LLM backend.

    Same ``(prompt, model)`` in, same bytes out -- including usage, confidence and
    injected failures. Constructed with :class:`~semcache.config.ProviderSettings`
    (not the root ``Settings``) so it depends on nothing it does not read.
    """

    name: str = "mock"

    def __init__(self, settings: ProviderSettings) -> None:
        self._settings = settings

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Return a deterministic answer, after a tier-scaled simulated round-trip."""
        started = time.perf_counter()
        seed = _digest(request.prompt, request.model)

        delay_s = tier_latency_seconds(request.model, self._settings.mock_latency_ms)
        # Always suspend, even at zero latency: callers' concurrency behaviour should
        # not change just because the fake is configured to be instant.
        await asyncio.sleep(delay_s)

        self._maybe_fail(request)

        text = self._render_answer(request, seed)
        hard = is_hard_prompt(request.prompt)

        input_chars = len(request.prompt) + len(request.system or "") + len(request.context or "")
        input_tokens = _estimate_tokens(input_chars)

        finish_reason = "stop"
        output_tokens = _estimate_tokens(len(text))
        budget = max(1, request.max_output_tokens)
        if output_tokens > budget:
            # Mirror a real provider: the answer is cut, not the request rejected.
            text = text[: budget * _CHARS_PER_TOKEN]
            output_tokens = _estimate_tokens(len(text))
            finish_reason = "length"

        confidence = self._confidence(seed, hard=hard)
        return CompletionResponse(
            text=text,
            model=request.model,
            usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
            provider=self.name,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            finish_reason=finish_reason,
            confidence=confidence,
            raw={
                "mock": True,
                "seed": seed[:8].hex(),
                "tier": model_tier_name(request.model),
                "hard_prompt": hard,
                "simulated_delay_ms": round(delay_s * 1000.0, 3),
            },
        )

    async def health(self) -> bool:
        """Always live: there is nothing to be unreachable."""
        return True

    async def aclose(self) -> None:
        """No connections to release."""

    # ------------------------------------------------------------------ internals
    def _maybe_fail(self, request: CompletionRequest) -> None:
        """Fail a fixed, hash-chosen subset of prompts.

        Hash-bucketed rather than random so that "which prompts fail" is a property of
        the corpus: a retry or circuit-breaker test replays identically every run.
        """
        rate = self._settings.mock_failure_rate
        if rate <= 0.0:
            return
        bucket = _frac(_digest(request.prompt, request.model, domain="failure"), 0)
        if bucket < rate:
            raise ProviderError(
                "mock provider injected failure",
                model=request.model,
                bucket=round(bucket, 6),
                failure_rate=rate,
            )

    def _render_answer(self, request: CompletionRequest, seed: bytes) -> str:
        """Assemble a plausible RAG answer. Longer for stronger tiers."""
        subject = _subject(request.prompt)
        opener = _pick(_OPENERS, seed, 0).format(
            subject=subject, Subject=subject[:1].upper() + subject[1:]
        )

        tier = model_tier_name(request.model)
        body_count = {"small": 1, "medium": 2, "large": 3}.get(tier, 2)
        bodies: list[str] = []
        for i in range(body_count):
            candidate = _pick(_BODIES, seed, 1 + i)
            if candidate not in bodies:
                bodies.append(candidate)

        parts = [opener, *bodies]
        if request.context:
            # Reference the context the way a grounded answer would, without echoing it.
            chunk = 1 + seed[8] % 4
            parts.append(
                f"This is drawn from the {len(request.context.split())} words of retrieved "
                f"context supplied with the question [ctx#{chunk}]."
            )
        if request.system:
            parts.append("Framed as requested by the system instruction.")
        parts.append(_pick(_CLOSERS, seed, 9))
        return " ".join(parts)

    def _confidence(self, seed: bytes, *, hard: bool) -> float:
        """Low for reasoning-shaped prompts, high otherwise.

        The band is wide enough to sit either side of the default escalation threshold
        (0.55) with margin, so the policy test is not measuring float noise.
        """
        jitter = _frac(seed, 16)
        value = 0.30 + jitter * 0.20 if hard else 0.80 + jitter * 0.15
        return round(value, 4)
