"""Upstream LLM providers.

The rest of the gateway imports :func:`build_provider` and the contracts from
``base``; concrete backends are an implementation detail of this package.
"""

from __future__ import annotations

from semcache.providers.base import CompletionRequest, CompletionResponse, LLMProvider
from semcache.providers.factory import build_provider
from semcache.providers.gemini import GeminiProvider
from semcache.providers.mock import MockProvider
from semcache.providers.resilience import (
    BreakerSnapshot,
    BreakerState,
    CircuitBreaker,
    ResilientProvider,
)

__all__ = [
    "BreakerSnapshot",
    "BreakerState",
    "CircuitBreaker",
    "CompletionRequest",
    "CompletionResponse",
    "GeminiProvider",
    "LLMProvider",
    "MockProvider",
    "ResilientProvider",
    "build_provider",
]
