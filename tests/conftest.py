"""Shared fixtures.

Unit tests must run with no infrastructure: no Redis, no Postgres, no model weights,
no network. Anything that needs those belongs in ``tests/integration`` behind the
``integration`` marker.
"""

from __future__ import annotations

import pytest

from semcache.config import (
    AppSettings,
    CacheSettings,
    EmbeddingSettings,
    Environment,
    PostgresSettings,
    ProviderSettings,
    RedisSettings,
    RoutingSettings,
    SecuritySettings,
    Settings,
    TelemetrySettings,
    get_settings,
)
from semcache.types import RequestId, TenantId


@pytest.fixture
def settings() -> Settings:
    """Hermetic settings: every external dependency disabled or faked."""
    return Settings(
        app=AppSettings(env=Environment.TEST, debug=True),
        redis=RedisSettings(enabled=False),
        postgres=PostgresSettings(enabled=False),
        embedding=EmbeddingSettings(backend="hash", dimensions=64, warmup_on_startup=False),
        cache=CacheSettings(),
        routing=RoutingSettings(),
        provider=ProviderSettings(backend="mock", mock_latency_ms=0),
        telemetry=TelemetrySettings(log_format="console", sink_enabled=False),
        security=SecuritySettings(auth_enabled=False, rate_limit_enabled=False),
    )


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> None:
    get_settings.cache_clear()


@pytest.fixture
def tenant() -> TenantId:
    return TenantId("t_test")


@pytest.fixture
def request_id() -> RequestId:
    return RequestId("req_test_0001")
