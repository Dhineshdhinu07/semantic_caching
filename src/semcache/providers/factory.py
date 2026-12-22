"""Provider construction.

One place decides which backend runs and what envelope it runs inside, so no call site
can accidentally talk to an upstream without a timeout and a breaker.
"""

from __future__ import annotations

from collections.abc import Callable

from semcache.config import ProviderSettings, Settings
from semcache.errors import ConfigError
from semcache.logging import get_logger
from semcache.providers.base import LLMProvider
from semcache.providers.gemini import GeminiProvider
from semcache.providers.mock import MockProvider
from semcache.providers.resilience import ResilientProvider

_log = get_logger(__name__)

_BACKENDS: dict[str, Callable[[ProviderSettings], LLMProvider]] = {
    "mock": MockProvider,
    "gemini": GeminiProvider,
}


def build_provider(settings: Settings) -> LLMProvider:
    """Build the configured backend, wrapped in :class:`ResilientProvider`.

    Raises :class:`~semcache.errors.ConfigError` for an unknown backend. That is a
    startup failure by design: discovering a bad provider name on the first request
    would mean a successful deploy that serves nothing.
    """
    backend = settings.provider.backend
    factory = _BACKENDS.get(backend)
    if factory is None:
        raise ConfigError(
            f"unknown provider backend {backend!r}",
            known=sorted(_BACKENDS),
        )

    inner = factory(settings.provider)
    _log.info(
        "provider_initialised",
        provider=inner.name,
        timeout_s=settings.provider.timeout_s,
        max_retries=settings.provider.max_retries,
        circuit_fail_threshold=settings.provider.circuit_fail_threshold,
    )
    return ResilientProvider(inner, settings.provider)
