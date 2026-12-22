"""Exception hierarchy.

Every error carries a stable machine-readable ``code`` so clients and dashboards can
branch on it without string-matching messages. HTTP status lives on the exception so
the API layer has a single generic handler instead of per-route try/except.
"""

from __future__ import annotations

from typing import Any


class SemcacheError(Exception):
    """Base class for every error the gateway raises deliberately."""

    code: str = "internal_error"
    status_code: int = 500
    retryable: bool = False

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


# --------------------------------------------------------------------- config
class ConfigError(SemcacheError):
    """Invalid or missing configuration. Fatal at startup, never at request time."""

    code = "config_error"
    status_code = 500


# ------------------------------------------------------------------ client-side
class BadRequestError(SemcacheError):
    code = "bad_request"
    status_code = 400


class AuthenticationError(SemcacheError):
    code = "unauthorized"
    status_code = 401


class RateLimitExceededError(SemcacheError):
    code = "rate_limited"
    status_code = 429
    retryable = True


class BudgetExceededError(SemcacheError):
    """Tenant blew through its spend cap. Not retryable until the window rolls."""

    code = "budget_exceeded"
    status_code = 402


class PayloadTooLargeError(SemcacheError):
    code = "payload_too_large"
    status_code = 413


# ------------------------------------------------------------------- upstream
class ProviderError(SemcacheError):
    """Any failure talking to the upstream model provider."""

    code = "provider_error"
    status_code = 502
    retryable = True


class ProviderTimeoutError(ProviderError):
    code = "provider_timeout"
    status_code = 504


class ProviderRateLimitedError(ProviderError):
    code = "provider_rate_limited"
    status_code = 429


class ProviderAuthError(ProviderError):
    """Bad or missing upstream credentials. Retrying will not help."""

    code = "provider_auth_error"
    status_code = 502
    retryable = False


class ProviderResponseError(ProviderError):
    """Upstream returned something we could not parse or that was blocked by safety."""

    code = "provider_response_error"
    status_code = 502
    retryable = False


class CircuitOpenError(ProviderError):
    """Breaker is open; we are shedding load rather than piling onto a sick upstream."""

    code = "circuit_open"
    status_code = 503
    retryable = True


# -------------------------------------------------------------- internal subsystems
class CacheError(SemcacheError):
    """Cache subsystem failure.

    Callers on the hot path must catch this and continue uncached: the cache is an
    optimization, never a dependency.
    """

    code = "cache_error"
    status_code = 500


class CacheUnavailableError(CacheError):
    code = "cache_unavailable"
    status_code = 503
    retryable = True


class EmbeddingError(SemcacheError):
    code = "embedding_error"
    status_code = 500


class RoutingError(SemcacheError):
    code = "routing_error"
    status_code = 500


class TelemetryError(SemcacheError):
    """Telemetry never fails a request; this exists for logging and tests."""

    code = "telemetry_error"
    status_code = 500


class ServiceOverloadedError(SemcacheError):
    """Concurrency ceiling reached. Backpressure, applied deliberately."""

    code = "overloaded"
    status_code = 503
    retryable = True
