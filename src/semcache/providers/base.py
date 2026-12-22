"""Upstream LLM provider contract.

Implementations live beside this file (``mock.py``, ``gemini.py``). The rest of the
gateway only ever sees :class:`LLMProvider`, which is what makes the provider
swappable by config and trivially fakeable in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from semcache.types import Usage


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    """One call to a model. Already routed: ``model`` is resolved, not a tier."""

    prompt: str
    model: str
    system: str | None = None
    context: str | None = None
    """Retrieved RAG context, rendered into the prompt by the provider."""

    max_output_tokens: int = 1024
    temperature: float = 0.2
    stop: tuple[str, ...] = ()
    timeout_s: float | None = None
    request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompletionResponse:
    """A model's answer plus the accounting the gateway needs."""

    text: str
    model: str
    usage: Usage
    provider: str
    latency_ms: float
    finish_reason: str = "stop"
    confidence: float | None = None
    """Self-reported or derived confidence in [0, 1], when the provider can supply it.

    Used by the escalation policy to decide whether a cheap answer is good enough.
    ``None`` means "unknown"; policies must treat that as "do not escalate on this
    signal alone".
    """

    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_truncated(self) -> bool:
        return self.finish_reason in {"length", "max_tokens"}


@runtime_checkable
class LLMProvider(Protocol):
    """A text-completion backend.

    Implementations must:

    * raise only :mod:`semcache.errors` provider exceptions (never raw SDK errors),
    * respect ``request.timeout_s`` (falling back to their configured default),
    * be safe to share across concurrent tasks,
    * never log prompt or response bodies at INFO or above.
    """

    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Run one completion. Raises a ``ProviderError`` subclass on failure."""
        ...

    async def health(self) -> bool:
        """Cheap liveness probe. Must not raise."""
        ...

    async def aclose(self) -> None:
        """Release connections. Called once on shutdown."""
        ...
