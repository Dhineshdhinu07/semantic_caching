"""Misconfiguration must be a startup failure, not a production incident.

The README claims this gateway "refuses to start misconfigured". These tests are what
make that claim true a year from now. Each one guards a mistake that is quiet at deploy
time and expensive later.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from semcache.config import (
    AppSettings,
    Environment,
    ProviderSettings,
    RedisSettings,
    SecuritySettings,
    Settings,
)
from semcache.errors import ConfigError
from semcache.providers import build_provider


class TestProductionGuards:
    """A bad production config must fail at construction, not at the first request."""

    def test_dev_bootstrap_key_cannot_reach_prod(self) -> None:
        # A bootstrap key left enabled in production is a full authentication bypass.
        with pytest.raises(ValidationError, match="dev_api_key"):
            Settings(
                app=AppSettings(env=Environment.PROD),
                security=SecuritySettings(dev_api_key=SecretStr("bootstrap")),
            )

    def test_debug_cannot_reach_prod(self) -> None:
        # Debug mode exposes internals in error responses.
        with pytest.raises(ValidationError, match="debug"):
            Settings(app=AppSettings(env=Environment.PROD, debug=True))

    def test_auth_cannot_be_disabled_in_prod(self) -> None:
        with pytest.raises(ValidationError, match="auth_enabled"):
            Settings(
                app=AppSettings(env=Environment.PROD),
                security=SecuritySettings(auth_enabled=False),
            )

    def test_a_correct_prod_config_builds(self) -> None:
        settings = Settings(
            app=AppSettings(env=Environment.PROD),
            security=SecuritySettings(auth_enabled=True),
        )
        assert settings.is_prod
        assert settings.security.dev_api_key is None


class TestRedisGuards:
    @pytest.mark.parametrize("db", ["1", "3", "15"])
    def test_non_zero_database_is_refused(self, db: str) -> None:
        # RediSearch cannot create an index on any db but 0. Caught here, the message
        # names the real problem; caught at runtime it reads like a permissions error.
        with pytest.raises(ValidationError, match="database 0"):
            RedisSettings(url=f"redis://localhost:6379/{db}")

    @pytest.mark.parametrize(
        "url",
        [
            "redis://localhost:6379/0",
            "redis://localhost:6379",
            "rediss://user:pass@example.com:6380/0",
        ],
    )
    def test_database_zero_and_bare_urls_are_accepted(self, url: str) -> None:
        assert RedisSettings(url=url).url == url


class TestProviderGuards:
    def test_gemini_without_a_key_fails_at_build(self) -> None:
        # Not at the first user request, when it would be a 502 instead of a crashloop.
        settings = Settings(provider=ProviderSettings(backend="gemini", api_key=None))
        with pytest.raises(ConfigError):
            build_provider(settings)

    def test_mock_backend_needs_no_key(self) -> None:
        settings = Settings(provider=ProviderSettings(backend="mock"))
        assert build_provider(settings) is not None


class TestPricingGuards:
    def test_missing_pricing_file_is_fatal(self) -> None:
        from pathlib import Path

        from semcache.routing.registry import ModelRegistry

        with pytest.raises(ConfigError, match="not found"):
            ModelRegistry.from_yaml(Path("/nonexistent/pricing.yaml"))


class TestEmptyBucketReporting:
    """An idle time bucket must report null, not zero.

    A SQL aggregate over no rows is 0, and a chart cannot tell that from a genuine
    zero — it draws a crash to the floor and a quiet gateway looks like a broken one.
    """

    def test_idle_bucket_nulls_its_rate_metrics(self) -> None:
        from semcache.api.routes.stats import _blank_empty_bucket

        row = {
            "bucket": "2026-12-23T00:00:00Z",
            "requests": 0,
            "hit_ratio": 0.0,
            "cost_usd": 0.0,
            "baseline_usd": 0.0,
            "saved_usd": 0.0,
            "p95_ms": 0.0,
            "avg_ms": 0.0,
        }
        out = _blank_empty_bucket(row)
        assert out["hit_ratio"] is None
        assert out["p95_ms"] is None
        assert out["avg_ms"] is None
        # Money is still a real zero: nothing was spent, and that is a fact.
        assert out["cost_usd"] == 0.0
        assert out["saved_usd"] == 0.0

    def test_busy_bucket_is_untouched(self) -> None:
        from semcache.api.routes.stats import _blank_empty_bucket

        row = {"requests": 12, "hit_ratio": 0.0, "p95_ms": 240.0, "avg_ms": 110.0}
        # A genuine 0.0 hit ratio over 12 requests must survive.
        assert _blank_empty_bucket(row) == row
