"""Typed, environment-driven configuration.

Every knob in the gateway is declared here. Nothing reads ``os.environ`` directly:
tests build a ``Settings`` object explicitly, production loads it from the environment.

Environment variables use the ``SEMCACHE_`` prefix and ``__`` to descend into a
section, e.g. ``SEMCACHE_CACHE__SIMILARITY_THRESHOLD=0.93``.
"""

from __future__ import annotations

import functools
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    """Deployment environment. Controls safety defaults."""

    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"
    TEST = "test"


class AppSettings(BaseModel):
    """Process-level and HTTP server settings."""

    name: str = "semcache-gateway"
    env: Environment = Environment.DEV
    debug: bool = False
    host: str = "0.0.0.0"  # noqa: S104 - containers must bind all interfaces
    port: int = 8000
    root_path: str = ""
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    request_timeout_s: float = Field(default=30.0, gt=0)
    max_concurrency: int = Field(default=128, gt=0, description="In-flight request ceiling.")
    shutdown_grace_s: float = Field(default=10.0, ge=0)


class RedisSettings(BaseModel):
    """Cache backing store. The gateway degrades to no-cache if this is unreachable."""

    enabled: bool = True
    url: str = "redis://localhost:6379/0"
    max_connections: int = Field(default=64, gt=0)
    socket_timeout_s: float = Field(default=1.0, gt=0, description="Fail fast: cache is optional.")
    connect_timeout_s: float = Field(default=1.0, gt=0)
    key_prefix: str = "semcache"
    index_name: str = "idx:semcache"
    health_check_interval_s: int = 30

    @field_validator("url")
    @classmethod
    def _must_be_db_zero(cls, v: str) -> str:
        """RediSearch refuses FT.CREATE on any database but 0.

        Without this check a URL ending in /1 fails at runtime with
        "Cannot create index on db != 0", which reads like a permissions problem
        and sends you looking in the wrong place.
        """
        path = urlparse(v).path.strip("/")
        if path and path != "0":
            raise ValueError(
                f"redis.url must use database 0 (got /{path}): "
                "the Redis query engine cannot create a vector index on another db"
            )
        return v


class PostgresSettings(BaseModel):
    """Telemetry store. Never on the request hot path (writes are batched off-thread)."""

    enabled: bool = True
    dsn: str = "postgresql+asyncpg://semcache:semcache@localhost:5432/semcache"
    pool_size: int = Field(default=10, gt=0)
    max_overflow: int = Field(default=10, ge=0)
    pool_timeout_s: float = Field(default=5.0, gt=0)
    statement_timeout_ms: int = Field(default=5_000, gt=0)
    echo: bool = False


class EmbeddingSettings(BaseModel):
    """Local embedding model. Runs in a thread pool so it never blocks the event loop."""

    backend: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimensions: int = Field(default=384, gt=0, description="Must match the model's output size.")
    normalize: bool = True
    batch_size: int = Field(default=32, gt=0)
    device: Literal["cpu", "cuda", "mps", "auto"] = "cpu"
    max_workers: int = Field(default=2, gt=0)
    cache_dir: Path | None = None
    warmup_on_startup: bool = True


DEFAULT_BACKEND_THRESHOLDS: Final[dict[str, float]] = {
    # A similarity threshold is a property of the EMBEDDING SPACE, not of the cache.
    # Different encoders put paraphrases at very different cosine values, so one
    # constant cannot serve both backends.
    #
    # Measured on a 20-question support corpus (190 unrelated pairs, 10 paraphrase
    # pairs) at 384 dimensions:
    #   sentence_transformers : paraphrases cluster high; 0.92 separates cleanly
    #   hash (feature hashing): paraphrases 0.75 mean / 0.47 min, unrelated 0.08 mean
    #                           / 0.40 max. At 0.92 this backend NEVER hits, which
    #                           would silently disable the semantic tier in the
    #                           keyless demo and in every unit test.
    "sentence_transformers": 0.92,
    "hash": 0.70,
}


class CacheSettings(BaseModel):
    """Three-tier cache plus the correctness guards that make semantic hits safe to serve."""

    enabled: bool = True

    # --- L0: per-process LRU -------------------------------------------------
    local_enabled: bool = True
    local_max_entries: int = Field(default=1_000, gt=0)
    local_ttl_s: int = Field(default=60, gt=0)

    # --- L1: exact-match on the normalized query ----------------------------
    exact_enabled: bool = True
    exact_ttl_s: int = Field(default=86_400, gt=0)

    # --- L2: vector similarity ----------------------------------------------
    semantic_enabled: bool = True
    semantic_ttl_s: int = Field(default=86_400, gt=0)
    similarity_threshold: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description="Cosine similarity floor for a candidate hit. Tune with the eval suite.",
    )
    top_k: int = Field(default=5, gt=0, description="Candidates pulled from the ANN index.")

    auto_calibrate_threshold: bool = Field(
        default=True,
        description="Use the embedding backend's calibrated threshold when one was not "
        "set explicitly. An explicit value always wins.",
    )
    backend_thresholds: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_BACKEND_THRESHOLDS),
        description="Per-embedding-backend similarity floors. See DEFAULT_BACKEND_THRESHOLDS.",
    )

    # --- correctness guards --------------------------------------------------
    shadow_mode: bool = Field(
        default=False,
        description="Log would-be semantic hits without serving them. Use to measure "
        "false-hit rate on real traffic before enforcing.",
    )
    verify_numbers: bool = True
    verify_entities: bool = True
    verify_negation: bool = True
    min_entity_overlap: float = Field(default=0.6, ge=0.0, le=1.0)

    # --- admission policy ----------------------------------------------------
    min_query_chars: int = Field(default=8, ge=0)
    max_query_chars: int = Field(default=4_000, gt=0)
    max_answer_chars: int = Field(default=32_000, gt=0)
    cache_errors: bool = False
    volatile_markers: tuple[str, ...] = (
        "today",
        "yesterday",
        "right now",
        "currently",
        "latest",
        "this week",
        "this month",
        "current price",
        "as of now",
    )

    # --- invalidation --------------------------------------------------------
    corpus_version: str = Field(
        default="v1",
        description="Bump to invalidate every entry after a RAG corpus reindex.",
    )
    prompt_version: str = "v1"


class RoutingSettings(BaseModel):
    """Cost-aware model selection."""

    enabled: bool = True
    pricing_path: Path = Path("config/pricing.yaml")
    default_tier: Literal["small", "medium", "large"] = "small"

    # complexity score in [0, 1] -> tier
    small_max_score: float = Field(default=0.35, ge=0.0, le=1.0)
    large_min_score: float = Field(default=0.70, ge=0.0, le=1.0)

    # learn difficulty from how similar past queries actually went
    neighborhood_enabled: bool = True
    neighborhood_k: int = Field(default=10, gt=0)
    neighborhood_weight: float = Field(default=0.25, ge=0.0, le=1.0)

    # escalate a weak cheap answer instead of always paying for the big model
    escalation_enabled: bool = True
    escalation_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    max_escalation_rate: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Circuit-breaker on escalations: above this share, stop escalating.",
    )

    # guards
    budget_guard_enabled: bool = True
    default_daily_budget_usd: float = Field(default=10.0, ge=0)
    latency_guard_enabled: bool = True
    latency_guard_p95_ms: float = Field(default=4_000.0, gt=0)


class ProviderSettings(BaseModel):
    """Upstream LLM provider and its resilience envelope."""

    backend: Literal["mock", "gemini"] = "mock"
    api_key: SecretStr | None = None
    timeout_s: float = Field(default=20.0, gt=0)
    connect_timeout_s: float = Field(default=5.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    backoff_base_s: float = Field(default=0.25, gt=0)
    backoff_max_s: float = Field(default=4.0, gt=0)

    circuit_fail_threshold: int = Field(default=5, gt=0)
    circuit_reset_s: float = Field(default=30.0, gt=0)
    circuit_half_open_max_calls: int = Field(default=2, gt=0)

    # mock provider knobs (deterministic, used by tests and the keyless demo)
    mock_latency_ms: int = Field(default=120, ge=0)
    mock_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class TelemetrySettings(BaseModel):
    """Metrics, traces, logs and the durable request record."""

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    metrics_enabled: bool = True
    metrics_path: str = "/metrics"

    tracing_enabled: bool = False
    otlp_endpoint: str = "http://localhost:4318/v1/traces"
    service_name: str = "semcache-gateway"

    sink_enabled: bool = True
    sink_batch_size: int = Field(default=50, gt=0)
    sink_flush_interval_s: float = Field(default=2.0, gt=0)
    sink_queue_maxsize: int = Field(default=10_000, gt=0)
    sink_spill_path: Path | None = Field(
        default=None,
        description="Where to buffer records if Postgres is down. None disables spill.",
    )


class SecuritySettings(BaseModel):
    """Tenant authentication, abuse limits and PII handling."""

    auth_enabled: bool = True
    api_key_header: str = "X-API-Key"
    dev_api_key: SecretStr | None = Field(
        default=None,
        description="Bootstrap key for local dev. Refused when env is prod.",
    )

    rate_limit_enabled: bool = True
    rate_limit_rpm: int = Field(default=120, gt=0)
    rate_limit_burst: int = Field(default=20, gt=0)

    pii_scan_enabled: bool = True
    pii_block_caching: bool = Field(
        default=True,
        description="Never persist an answer whose query looked like it contained PII.",
    )
    redact_query_in_logs: bool = True


class Settings(BaseSettings):
    """Root settings object. Build once per process via :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_prefix="SEMCACHE_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    app: AppSettings = Field(default_factory=AppSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    provider: ProviderSettings = Field(default_factory=ProviderSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)

    def model_post_init(self, __context: object) -> None:
        if self.app.env is Environment.PROD:
            if self.security.dev_api_key is not None:
                raise ValueError("security.dev_api_key must not be set when app.env=prod")
            if not self.security.auth_enabled:
                raise ValueError("security.auth_enabled must be true when app.env=prod")
            if self.app.debug:
                raise ValueError("app.debug must be false when app.env=prod")

    def calibrated(self) -> Settings:
        """Return settings with the similarity threshold matched to the embedding backend.

        Call this once at startup and pass the result downstream. A threshold tuned for
        sentence-transformers applied to the hash backend yields a cache that never hits;
        the failure is silent, which is the worst kind.

        An explicitly configured ``similarity_threshold`` is never overridden — a value
        someone set on purpose, including via the environment, always wins.
        """
        if not self.cache.auto_calibrate_threshold:
            return self
        if "similarity_threshold" in self.cache.model_fields_set:
            return self

        target = self.cache.backend_thresholds.get(self.embedding.backend)
        if target is None or target == self.cache.similarity_threshold:
            return self

        return self.model_copy(
            update={"cache": self.cache.model_copy(update={"similarity_threshold": target})}
        )

    @property
    def is_prod(self) -> bool:
        return self.app.env is Environment.PROD


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton. Cleared in tests via ``get_settings.cache_clear()``."""
    return Settings()
